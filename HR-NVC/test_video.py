import argparse
import concurrent.futures
import json
import multiprocessing
import os
import time

import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

from src.global_motion import ConfLSQEstimator, FixedLengthParamQuantizer
from src.models.video_model import IPPHierarchicalVideoCodec
from src.models.common_model import get_code_seq
from src.utils.common import str2bool, create_folder, generate_log_json, dump_json
from src.utils.video_reader import PNGReader
from src.utils.video_writer import PNGWriter


def parse_args():
    parser = argparse.ArgumentParser(description="HR-NVC testing script")

    parser.add_argument(
        "--i_frame_model_path",
        type=str,
        required=True,
        help="path of the intra-frame weights",
    )
    parser.add_argument(
        "--b_frame_model_path",
        type=str,
        required=True,
        help="path of the inter-frame weights",
    )
    parser.add_argument(
        "--gm_affine_ckpt",
        type=str,
        default=None,
        help="optional v4e checkpoint overriding the weights embedded in the B-frame model",
    )
    global_motion_group = parser.add_mutually_exclusive_group()
    global_motion_group.add_argument("--enable_global_motion", action="store_true")
    global_motion_group.add_argument("--disable_global_motion", action="store_true")
    parser.add_argument("--rate_num", type=int, default=4)
    parser.add_argument(
        "--q_indexes",
        type=int,
        nargs="+",
        default=None,
        help="quantization indexes; default is [3, 2, 1, 0]",
    )
    parser.add_argument("--test_config", type=str, required=True)
    parser.add_argument("--worker", "-w", type=int, default=1)
    parser.add_argument("--cuda", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--cuda_device", default=None)
    parser.add_argument(
        "--write_stream", type=str2bool, nargs="?", const=True, default=False
    )
    parser.add_argument("--stream_path", type=str, default="out_bin")
    parser.add_argument("--force_intra_period", type=int, default=32)
    parser.add_argument("--force_frame_num", type=int, default=97)
    parser.add_argument("--save_decoded_frame", type=str2bool, default=False)
    parser.add_argument("--decoded_frame_path", type=str, default="decoded_frames")
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--verbose", type=int, default=0)

    return parser.parse_args()


def np_image_to_tensor(img):
    return torch.from_numpy(img).float().unsqueeze(0)


def PSNR(input1, input2):
    mse = F.mse_loss(input1 / 255, input2 / 255)
    return 10 * np.log10(1.0 / mse.item())


model = None


def run_coding_pass(coding_model, args, q_index, mode, recon_writer=None):
    frame_num = args["frame_num"]
    gop_size = args["gop_size"]
    assert (
        frame_num - 1
    ) % gop_size == 0, f"frame_num must be 1 + {gop_size} * k, got {frame_num}"
    verbose = args["verbose"] if "verbose" in args else 0

    src_reader = PNGReader(args["src_path"], args["src_width"], args["src_height"])

    seq_idx, _, _ = get_code_seq(gop_size)
    seq_idx[0] = 0

    frame_types = [None] * frame_num
    psnrs = [None] * frame_num
    bits = [None] * frame_num
    extra = {
        "mv_bpp": [0.0] * frame_num,
        "res_bpp": [0.0] * frame_num,
        "img_bpp": [0.0] * frame_num,
        "gm_bpp": [0.0] * frame_num,
    }
    frame_pixel_num = args["src_width"] * args["src_height"]

    start_time = time.time()
    data_tmp = [None] * gop_size
    device = coding_model.device

    def process_frame(poc, x):
        frame_start_time = time.time()
        x = x.to(device)
        coding_model.feed_validate_data(x)
        if mode == "validate":
            coding_model.validate_forward(q_index)
        elif mode == "encode":
            coding_model.encode(q_index)
        else:
            coding_model.decode()
        psnr = PSNR(coding_model.x_rec, x)
        frame_types[poc] = 0 if coding_model.frame_type == "i" else 1
        psnrs[poc] = psnr
        bits[poc] = coding_model.rate * frame_pixel_num
        extra["mv_bpp"][poc] = coding_model.mv_rate
        extra["res_bpp"][poc] = coding_model.res_rate
        extra["img_bpp"][poc] = coding_model.img_rate
        extra["gm_bpp"][poc] = coding_model.gm_rate
        frame_end_time = time.time()
        if verbose >= 2:
            print(
                f"poc {poc:3d}, {coding_model.frame_type} frame, "
                f"{frame_end_time - frame_start_time:.3f} seconds, "
                f"bpp: {coding_model.rate:.4f}, PSNR: {psnr:.4f}"
            )
        if recon_writer is not None:
            rgb_np = (coding_model.x_rec / 255).squeeze(0).cpu().numpy()
            recon_writer.write_the_frame(rgb=rgb_np, src_format="rgb", idx=poc + 1)

    for idx in range(frame_num):
        rgb = src_reader.read_the_frame(idx + 1, dst_format="rgb")
        x = np_image_to_tensor(rgb) * 255.0
        if idx == 0:
            data_tmp = [(0, x)] * gop_size
            process_frame(0, x)
            continue
        data_tmp[idx % gop_size] = (idx, x)
        if idx % gop_size == 0:
            for idx_ in range(gop_size):
                poc, data = data_tmp[seq_idx[idx_ % gop_size]]
                process_frame(poc, data)

    test_time = time.time() - start_time
    return frame_types, bits, psnrs, test_time, extra


def encode_one(args):
    global model

    sub_dir_name = args["video_path"]
    bin_path = os.path.join(
        args["stream_path"], sub_dir_name, f"{args['rate_idx']}.bin"
    )

    recon_writer = None
    if args["save_decoded_frame"]:
        recon_path = os.path.join(
            args["decoded_frame_path"], sub_dir_name, str(args["rate_idx"])
        )
        create_folder(recon_path)
        recon_writer = PNGWriter(recon_path, args["src_width"], args["src_height"])

    q_index = args["q_index"]
    frame_pixel_num = args["src_width"] * args["src_height"]
    model.frames["p"].global_motion_enabled = (
        args["enable_global_motion"] or frame_pixel_num >= 1920 * 1080
    )

    if not args["write_stream"]:
        model.set_eval()
        frame_types, bits, psnrs, test_time, extra = run_coding_pass(
            model, args, q_index, "validate", recon_writer
        )
    else:
        model.set_eval(bin_path)
        _, enc_bits, enc_psnrs, enc_time, _ = run_coding_pass(
            model, args, q_index, "encode"
        )
        model.encode_end()

        model.reset_for_decode()
        model.set_eval(bin_path)
        frame_types, bits, psnrs, dec_time, extra = run_coding_pass(
            model, args, q_index, "decode", recon_writer
        )
        model.decode_end()
        test_time = enc_time + dec_time
        extra["enc_est_bpp"] = list(np.array(enc_bits) / frame_pixel_num)
        extra["enc_est_psnr"] = enc_psnrs

    msssims = [0.0] * args["frame_num"]
    log_result = generate_log_json(
        args["frame_num"],
        frame_pixel_num,
        test_time,
        frame_types,
        bits,
        psnrs,
        msssims,
        verbose=True,
    )
    log_result["frame_mv_bpp"] = extra["mv_bpp"]
    log_result["frame_res_bpp"] = extra["res_bpp"]
    log_result["frame_img_bpp"] = extra["img_bpp"]
    log_result["frame_gm_bpp"] = extra["gm_bpp"]
    if args["write_stream"]:
        log_result["enc_est_bpp"] = extra["enc_est_bpp"]
        log_result["enc_est_psnr"] = extra["enc_est_psnr"]
        log_result["entropy_bpp"] = log_result["ave_all_frame_bpp"]
        log_result["bin_bytes"] = os.path.getsize(bin_path)
        log_result["ave_all_frame_bpp"] = (
            log_result["bin_bytes"] * 8 / (args["frame_num"] * frame_pixel_num)
        )
        log_result["bin_bpp"] = log_result["ave_all_frame_bpp"]

    log_result["ds_name"] = args["ds_name"]
    log_result["video_path"] = args["video_path"]
    log_result["rate_idx"] = args["rate_idx"]
    return log_result


def init_func(args):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(3407)
    torch.set_num_threads(1)
    np.random.seed(seed=3407)
    gpu_num = 0
    if args.cuda:
        gpu_num = torch.cuda.device_count()

    process_name = multiprocessing.current_process().name
    process_idx = int(process_name[process_name.rfind("-") + 1 :])
    gpu_id = -1
    if gpu_num > 0:
        gpu_id = process_idx % gpu_num
    if gpu_id >= 0:
        device = f"cuda:{gpu_id}"
    else:
        device = "cpu"

    global model
    model = IPPHierarchicalVideoCodec(
        device=device, intra_period=args.force_intra_period
    )
    model.resume(args.i_frame_model_path, args.b_frame_model_path)
    model.move_to_device()
    if args.disable_global_motion and args.gm_affine_ckpt:
        raise ValueError("--disable_global_motion conflicts with --gm_affine_ckpt")
    gm_ckpt = None
    if not args.disable_global_motion:
        if args.gm_affine_ckpt:
            gm_ckpt = torch.load(
                args.gm_affine_ckpt, map_location="cpu", weights_only=True
            )
        else:
            b_ckpt = torch.load(
                args.b_frame_model_path, map_location="cpu", weights_only=True
            )
            gm_ckpt = b_ckpt.get("gm_affine")
    if gm_ckpt is not None:
        gm_cfg = gm_ckpt.get("config", {})
        estimator = ConfLSQEstimator(
            motion_model="affine",
            downsample=gm_cfg.get("downsample", 4),
            base_channels=gm_cfg.get("base_channels", 32),
            max_translation=gm_cfg.get("max_translation", 512.0),
            max_scale_dev=gm_cfg.get("max_scale_dev", 0.25),
            max_rotation_deg=gm_cfg.get("max_rotation_deg", 15.0),
            spynet_ckpt=None,
        )
        estimator.load_state_dict(gm_ckpt["state_dict"], strict=True)
        estimator.eval()
        estimator.requires_grad_(False)
        estimator.to(device)
        quantizer = FixedLengthParamQuantizer(
            estimator.motion_model, estimator.param_scale, bits=10
        )
        model.frames["p"].set_global_motion(estimator, quantizer)
    model.set_eval()

    if args.write_stream:
        model.update()


def main():
    begin_time = time.time()

    torch.backends.cudnn.enabled = True
    args = parse_args()

    if args.cuda_device is not None and args.cuda_device != "":
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_device
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    worker_num = args.worker
    assert worker_num >= 1
    assert args.force_intra_period == 32, "only intra period 32 is supported"

    with open(args.test_config) as f:
        config = json.load(f)

    multiprocessing.set_start_method("spawn")
    threadpool_executor = concurrent.futures.ProcessPoolExecutor(
        max_workers=worker_num, initializer=init_func, initargs=(args,)
    )
    objs = []

    count_frames = 0
    count_sequences = 0

    rate_num = args.rate_num
    if args.q_indexes is not None:
        assert len(args.q_indexes) == rate_num
        q_indexes = args.q_indexes
    else:
        q_indexes = [3, 2, 1, 0][:rate_num]

    print(f"testing {rate_num} rates, using q_indexes: ", end="")
    for q in q_indexes:
        print(f"{q}, ", end="")
    print()

    root_path = config["root_path"]
    config = config["test_classes"]
    for ds_name in config:
        if config[ds_name]["test"] == 0:
            continue
        if config[ds_name]["src_type"] != "png":
            raise ValueError("only PNG input is supported")
        for seq_name in config[ds_name]["sequences"]:
            count_sequences += 1
            for rate_idx in range(rate_num):
                cur_args = {}
                cur_args["rate_idx"] = rate_idx
                cur_args["q_index"] = q_indexes[rate_idx]
                cur_args["enable_global_motion"] = args.enable_global_motion
                cur_args["video_path"] = seq_name
                cur_args["src_height"] = config[ds_name]["sequences"][seq_name][
                    "height"
                ]
                cur_args["src_width"] = config[ds_name]["sequences"][seq_name]["width"]
                cur_args["gop_size"] = args.force_intra_period
                cur_args["frame_num"] = config[ds_name]["sequences"][seq_name]["frames"]
                if args.force_frame_num > 0:
                    cur_args["frame_num"] = args.force_frame_num
                cur_args["dataset_path"] = os.path.join(
                    root_path, config[ds_name]["base_path"]
                )
                cur_args["src_path"] = os.path.join(cur_args["dataset_path"], seq_name)
                cur_args["write_stream"] = args.write_stream
                cur_args["stream_path"] = args.stream_path
                cur_args["save_decoded_frame"] = args.save_decoded_frame
                cur_args["decoded_frame_path"] = f"{args.decoded_frame_path}"
                cur_args["ds_name"] = ds_name
                cur_args["verbose"] = args.verbose

                count_frames += cur_args["frame_num"]

                obj = threadpool_executor.submit(encode_one, cur_args)
                objs.append(obj)

    results = []
    for obj in tqdm(objs):
        result = obj.result()
        results.append(result)

    log_result = {}
    for ds_name in config:
        if config[ds_name]["test"] == 0:
            continue
        log_result[ds_name] = {}
        for seq in config[ds_name]["sequences"]:
            log_result[ds_name][seq] = {}
            for rate in range(rate_num):
                for res in results:
                    if (
                        res["rate_idx"] == rate
                        and ds_name == res["ds_name"]
                        and seq == res["video_path"]
                    ):
                        log_result[ds_name][seq][f"{rate:03d}"] = res

    out_json_dir = os.path.dirname(args.output_path)
    if len(out_json_dir) > 0:
        create_folder(out_json_dir, True)
    with open(args.output_path, "w") as fp:
        dump_json(log_result, fp, float_digits=6, indent=2)

    total_minutes = (time.time() - begin_time) / 60
    print("Test finished")
    print(f"Tested {count_frames} frames from {count_sequences} sequences")
    print(f"Total elapsed time: {total_minutes:.1f} min")


if __name__ == "__main__":
    main()
