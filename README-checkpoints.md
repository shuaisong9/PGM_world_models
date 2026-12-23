# Checkpoints

The trained CarRacing checkpoints are on Hugging Face at
[huggingface.co/dionessa/world-models-pgm](https://huggingface.co/dionessa/world-models-pgm).
Each file name below is a direct download link.

To download all the checkpoints listed here into the folders the scripts expect, run this from the repository root:

```bash
BASE=https://huggingface.co/dionessa/world-models-pgm/resolve/main
for f in \
  exp_dir/vae/best.tar \
  exp_dir/mdrnn/best.tar \
  exp_dir/memory/rssm_long/best.tar \
  exp_dir/memory/rssm/best.tar \
  exp_dir/rssm_pixel/pixel_init/best.tar \
  exp_dir/rssm_pixel/pixel_scratch/best.tar \
  exp_dir/kvae/joint_k8_long/best.tar \
  exp_dir/memory/lstm_diffusion_v2/best.tar \
  exp_dir/memory/ensemble5_lstm_mdrnn_v2/best.tar \
  exp_dir/memory/ssm_mdrnn/best.tar \
  exp_dir/ctrl_original/best.tar \
  exp_dir/ctrl_original_dream_tau1.15_nocap/best.tar \
  exp_dir/ctrl_rssm_long/best.tar \
  exp_dir/ctrl_rssm_dream_nocap/best.tar \
  exp_dir/ctrl_pixel_init/best.tar \
  exp_dir/ctrl_pixel_scratch_dream_nocap/best.tar \
  exp_dir_kvae_joint_k8_long/ctrl_kvae_joint_k8_long/best.tar \
  exp_dir_kvae_joint_k8_long/ctrl_kvae_joint_k8_long_dream_nocap/best.tar \
  exp_dir/ctrl_lstm_diffusion_v2/best.tar \
  exp_dir/ctrl_ensemble5_lstm_mdrnn_v2/best.tar \
  exp_dir/ctrl_ssm_mdrnn/best.tar
do curl -L --create-dirs -o "$f" "$BASE/$f"; done
```

## World models

| Model | Memory | Controller (real game) | Controller (dream) |
|---|---|---|---|
| VAE (shared vision model) | [`exp_dir/vae/best.tar`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/vae/best.tar) | | |
| original MDN-LSTM | [`exp_dir/mdrnn/best.tar`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/mdrnn/best.tar) | [`ctrl_original`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/ctrl_original/best.tar) | [`ctrl_original_dream_tau1.15_nocap`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/ctrl_original_dream_tau1.15_nocap/best.tar) |
| latent RSSM | [`exp_dir/memory/rssm_long/best.tar`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/memory/rssm_long/best.tar) | [`ctrl_rssm_long`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/ctrl_rssm_long/best.tar) | [`ctrl_rssm_dream_nocap`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/ctrl_rssm_dream_nocap/best.tar), with memory [`exp_dir/memory/rssm/best.tar`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/memory/rssm/best.tar) |
| RSSM V+M | [`exp_dir/rssm_pixel/pixel_init/best.tar`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/rssm_pixel/pixel_init/best.tar) | [`ctrl_pixel_init`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/ctrl_pixel_init/best.tar) | [`ctrl_pixel_scratch_dream_nocap`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/ctrl_pixel_scratch_dream_nocap/best.tar), with memory [`exp_dir/rssm_pixel/pixel_scratch/best.tar`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/rssm_pixel/pixel_scratch/best.tar) |
| KVAE | [`exp_dir/kvae/joint_k8_long/best.tar`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/kvae/joint_k8_long/best.tar) | [`ctrl_kvae_joint_k8_long`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir_kvae_joint_k8_long/ctrl_kvae_joint_k8_long/best.tar) | [`ctrl_kvae_joint_k8_long_dream_nocap`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir_kvae_joint_k8_long/ctrl_kvae_joint_k8_long_dream_nocap/best.tar) |

## Different memories in the original World Model structure

| Memory | Memory checkpoint | Controller |
|---|---|---|
| MDN-LSTM | [`exp_dir/mdrnn/best.tar`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/mdrnn/best.tar) | [`ctrl_original`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/ctrl_original/best.tar) |
| Diffusion-LSTM | [`exp_dir/memory/lstm_diffusion_v2/best.tar`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/memory/lstm_diffusion_v2/best.tar) | [`ctrl_lstm_diffusion_v2`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/ctrl_lstm_diffusion_v2/best.tar) |
| ensemble MDN-LSTM | [`exp_dir/memory/ensemble5_lstm_mdrnn_v2/best.tar`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/memory/ensemble5_lstm_mdrnn_v2/best.tar) | [`ctrl_ensemble5_lstm_mdrnn_v2`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/ctrl_ensemble5_lstm_mdrnn_v2/best.tar) |
| MDN-SSM | [`exp_dir/memory/ssm_mdrnn/best.tar`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/memory/ssm_mdrnn/best.tar) | [`ctrl_ssm_mdrnn`](https://huggingface.co/dionessa/world-models-pgm/resolve/main/exp_dir/ctrl_ssm_mdrnn/best.tar) |
