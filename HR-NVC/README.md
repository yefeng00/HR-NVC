# HR-NVC

## Environment

Python 3.11 on Linux x86-64.

```bash
pip install -r requirements.txt
```

## Test

Download the I- and B-frame checkpoints from [PKU Disk](https://disk.pku.edu.cn/anyshare/zh-cn/dir/1ED70415BEB6469EAF0F39A04EA810FE/67C41C64849B4A99B77DA5FC1B71393D) and place `cvpr2023_image_psnr.pth.tar` and `hrnvc_b_frame_weights.pth` in `checkpoints/release/`.

Configure the PNG dataset in `dataset_config_example_rgb.json`; images are named `im00001.png`, `im00002.png`, and so on.

Entropy estimation:

```bash
python test_video.py \
  --i_frame_model_path checkpoints/release/cvpr2023_image_psnr.pth.tar \
  --b_frame_model_path checkpoints/release/hrnvc_b_frame_weights.pth \
  --test_config dataset_config_example_rgb.json \
  --rate_num 4 --cuda 1 --cuda_device 0 --worker 1 \
  --write_stream 0 --force_intra_period 32 --force_frame_num 97 \
  --output_path output_estimate.json
```

Real encoding and decoding:

```bash
python test_video.py \
  --i_frame_model_path checkpoints/release/cvpr2023_image_psnr.pth.tar \
  --b_frame_model_path checkpoints/release/hrnvc_b_frame_weights.pth \
  --test_config dataset_config_example_rgb.json \
  --rate_num 4 --cuda 1 --cuda_device 0 --worker 1 \
  --write_stream 1 --stream_path out_bin \
  --force_intra_period 32 --force_frame_num 97 \
  --output_path output_real.json
```

Global motion is enabled by default at 1920×1080 and above. Use `--enable_global_motion` or `--disable_global_motion` to override the default.

## Acknowledgement

The implementation is based on CompressAI and DCVC.
