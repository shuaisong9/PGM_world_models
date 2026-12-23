""" Training VAE """
import argparse
from os.path import join, exists
from os import mkdir
import os

from tqdm import tqdm
import torch
import torch.utils.data
from torch import optim
from torch.nn import functional as F
from torchvision import transforms
from torchvision.utils import save_image

from models.vae import VAE

from utils.misc import save_checkpoint
from utils.misc import LSIZE, RED_SIZE
## WARNING : THIS SHOULD BE REPLACE WITH PYTORCH 0.5
from utils.learning import EarlyStopping
from utils.learning import ReduceLROnPlateau
from data.loaders import RolloutObservationDataset

parser = argparse.ArgumentParser(description='VAE Trainer')
parser.add_argument('--batch-size', type=int, default=32, metavar='N',
                    help='input batch size for training (default: 32)')
parser.add_argument('--epochs', type=int, default=1000, metavar='N',
                    help='number of epochs to train (default: 1000)')
parser.add_argument('--logdir', type=str, help='Directory where results are logged')
parser.add_argument('--noreload', action='store_true',
                    help='Best model is not reloaded if specified')
parser.add_argument('--nosamples', action='store_true',
                    help='Does not save samples during training if specified')
parser.add_argument('--data_dir', type=str, default='datasets/carracing')
parser.add_argument('--seed', type=int, default=123)
parser.add_argument('--buffer_size', type=int, default=200,
                    help='files per buffer; >= #train files makes one epoch one full pass')
parser.add_argument('--no_flip', action='store_true',
                    help='no random horizontal flip (Duckietown: mirroring a lane image flips the sign of the lane offset)')
parser.add_argument('--num_workers', type=int, default=8)


args = parser.parse_args()

from utils.runlog import log_run, seed_everything
import wandb
wandb.init(config=vars(args))
cuda = torch.cuda.is_available()

seed_everything(args.seed)
torch.backends.cudnn.benchmark = False   # deterministic conv algorithm choice
torch.backends.cudnn.deterministic = True

device = torch.device("cuda" if cuda else "cpu")

transform_train = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((RED_SIZE, RED_SIZE)),
    *([] if args.no_flip else [transforms.RandomHorizontalFlip()]),
    transforms.ToTensor(),
])

transform_test = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((RED_SIZE, RED_SIZE)),
    transforms.ToTensor(),
])

DATA = os.path.join(os.environ.get("SLURM_TMPDIR", "."), args.data_dir)
# "test" below is the validation split: model selection never sees the test split
dataset_train = RolloutObservationDataset(DATA, transform_train, args.buffer_size, split="train")
dataset_test = RolloutObservationDataset(DATA, transform_test, args.buffer_size, split="val")
gen = torch.Generator().manual_seed(args.seed)
train_loader = torch.utils.data.DataLoader(
    dataset_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, generator=gen)
test_loader = torch.utils.data.DataLoader(
    dataset_test, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)


model = VAE(3, LSIZE).to(device)
optimizer = optim.Adam(model.parameters())
scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=5)
earlystopping = EarlyStopping('min', patience=30)

# Reconstruction + KL divergence losses summed over all elements and batch
def loss_function(recon_x, x, mu, logsigma):
    """ VAE loss function """
    BCE = F.mse_loss(recon_x, x, reduction='sum')

    # see Appendix B from VAE paper:
    # Kingma and Welling. Auto-Encoding Variational Bayes. ICLR, 2014
    # https://arxiv.org/abs/1312.6114
    # 0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    KLD = -0.5 * torch.sum(1 + 2 * logsigma - mu.pow(2) - (2 * logsigma).exp())
    return BCE + KLD


def train(epoch):
    """ One training epoch """
    model.train()
    dataset_train.load_next_buffer()
    train_loss = 0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch:4d}", ncols=110, mininterval=5)
    for data in pbar:
        data = data.to(device)
        optimizer.zero_grad()
        recon_batch, mu, logvar = model(data)
        loss = loss_function(recon_batch, data, mu, logvar)
        loss.backward()
        train_loss += loss.item()
        optimizer.step()
        pbar.set_postfix(loss=f"{loss.item() / len(data):.3f}", refresh=False)
    return train_loss / len(train_loader.dataset), pbar

def test():
    """ One test epoch """
    model.eval()
    dataset_test.load_next_buffer()
    test_loss = 0
    with torch.no_grad():
        for data in test_loader:
            data = data.to(device)
            recon_batch, mu, logvar = model(data)
            test_loss += loss_function(recon_batch, data, mu, logvar).item()

    test_loss /= len(test_loader.dataset)
    print('====> Test set loss: {:.4f}'.format(test_loss))
    return test_loss

# check vae dir exists, if not, create it
vae_dir = join(args.logdir, 'vae')
os.makedirs(join(vae_dir, 'samples'), exist_ok=True)
log_run(vae_dir, vars(args), args.seed)

reload_file = join(vae_dir, 'best.tar')
if not args.noreload and exists(reload_file):
    state = torch.load(reload_file)
    print("Reloading model at epoch {}"
          ", with test error {}".format(
              state['epoch'],
              state['precision']))
    model.load_state_dict(state['state_dict'])
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    earlystopping.load_state_dict(state['earlystopping'])


cur_best = None

for epoch in range(1, args.epochs + 1):
    train_loss, pbar = train(epoch)
    test_loss = test()
    pbar.set_postfix(train=f"{train_loss:.3f}", test=f"{test_loss:.3f}",
                     lr=f"{optimizer.param_groups[0]['lr']:.0e}")
    pbar.close()
    wandb.log({"epoch": epoch, "train/loss": train_loss, "test/loss": test_loss,
               "lr": optimizer.param_groups[0]["lr"]}, step=epoch)
    scheduler.step(test_loss)
    earlystopping.step(test_loss)

    # checkpointing
    best_filename = join(vae_dir, 'best.tar')
    filename = join(vae_dir, 'checkpoint.tar')
    is_best = not cur_best or test_loss < cur_best
    if is_best:
        cur_best = test_loss

    save_checkpoint({
        'epoch': epoch,
        'state_dict': model.state_dict(),
        'precision': test_loss,
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'earlystopping': earlystopping.state_dict()
    }, is_best, filename, best_filename)



    if not args.nosamples:
        with torch.no_grad():
            sample = torch.randn(RED_SIZE, LSIZE).to(device)
            sample = model.decoder(sample).cpu()
            save_image(sample.view(64, 3, RED_SIZE, RED_SIZE),
                       join(vae_dir, 'samples/sample_' + str(epoch) + '.png'))
            wandb.log({"samples": wandb.Image(
                join(vae_dir, 'samples/sample_' + str(epoch) + '.png'))}, step=epoch)

    if earlystopping.stop:
        print("End of Training because of early stopping at epoch {}".format(epoch))
        break

wandb.finish()
