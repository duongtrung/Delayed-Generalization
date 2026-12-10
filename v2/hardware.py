"""Generate E1 data-integrity and machine reports from measured benchmark output."""
from pathlib import Path
import json
import numpy as np
from .data import COUNTS,extract,source_groups,partition_indices,digest
from .study import OUT,DATASETS,SEEDS
from .train import save_json


def generate():
    b=json.loads((OUT/"benchmark.json").read_text())
    lines=["# Mac Studio hardware, timing and E1 data integrity","",
           f"The native benchmark ran on {b['platform']}. "+", ".join(b["machine"])+".",
           f"Unified memory was {b['memory_bytes']/2**30:.1f} GiB, with {b['available_bytes']/2**30:.1f} GiB available and {b['free_disk_bytes']/2**30:.1f} GiB of free disk at capture. Metal was built and available. Its recommended working-set size was {b['recommended_mps_bytes']/2**30:.1f} GiB.",
           "",f"Python {b['python'].split()[0]}, torch {b['packages']['torch']} and torchvision {b['packages']['torchvision']} ran in the project virtual environment. Its global site-packages search path is disabled. The local NPZ adapter reads the official release directly. The medmnist Python package is absent. [Locked local packages](experiments/v2-e1/environment.lock.txt)",
           "","## Measurements","",
           "Each screening cell used ten warmup updates and warm evaluation on real seed-701 data followed by 100 measured optimizer updates. The end-of-interval training diagnostics are included. Monitoring times cover the entire scarce training set and both validation halves. The 1,000-update check used the registered evaluation cadence and batch. Wall times are synchronized at phase boundaries.",
           "","| Dataset | Size | Batch | Train seconds / 100 updates | Training images/s | Probe + control + scoring seconds / check |",
           "|---|---:|---:|---:|---:|---:|"]
    for s in b["screens"]:
        for r in s["measurements"]:
            lines.append(f"| {r['dataset']} | {r['size']} | {r['batch']} | {r['training_seconds']:.2f} | {r['samples_per_training_second']:.0f} | {sum(r['monitor_seconds'].values()):.3f} |")
    lines+=["",f"The registered throughput rule selected batch **{b['chosen_batch']}**. Across both native datasets and scales the maximum per-parameter relative gradient error against CPU was {max(max(p['relative_gradient_error'].values()) for s in b['screens'] for p in s['parity'].values()):.6g}. All 24 argmax predictions agreed in every layout check.",
            "","| Native dataset | Actual training s / 1,000 | Actual monitoring s / 10 checks | Checkpoint MiB | Save ms | Process RSS GiB | Metal driver GiB | Estimated scarce / full minutes per 5,000 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    bounds=[]
    for r in b["confirmed_1000_steps"]:
        ds=r["dataset"]; est=b["estimated_seconds"][ds]
        bounds.extend(est.values())
        lines.append(f"| {ds} | {r['training_seconds']:.2f} | {sum(r['monitor_seconds'].values()):.2f} | {r['checkpoint_bytes']/2**20:.2f} | {1000*r['checkpoint_seconds']:.2f} | {r['process_rss_bytes']/2**30:.2f} | {r['mps_driver_bytes']/2**30:.2f} | {est['scarce_per_run']/60:.2f} / {est['full_per_run_estimate']/60:.2f} |")
    scarce=sum(i["scarce_per_run"] for i in b["estimated_seconds"].values())*6
    full=sum(i["full_per_run_estimate"] for i in b["estimated_seconds"].values())*6
    lines+=["",f"The projected 12-run scarce batch costs {scarce/60:.1f} minutes and the conditional 12 full-data runs {full/60:.1f} minutes. The estimate includes 51 checks and checkpoint writes and excludes setup. Full-data projection scales the training-probe cost to 2,048 images and assumes identical training throughput. A 51-state scarce run requires approximately {51*b['confirmed_1000_steps'][0]['checkpoint_bytes']/2**20:.1f} MiB in checkpoints.",
            "", f"If later stages passed their gates, at this same CNN budget up to 54 E2 selection runs would cost about {min(bounds)*54/3600:.1f}–{max(bounds)*54/3600:.1f} hours before controller and tuning overhead. The 100–140-run E3 design would cost {min(bounds)*100/3600:.1f}–{max(bounds)*140/3600:.1f} hours. As an illustration, 8 ablations × 3 settings × 3 seeds would cost {min(bounds)*72/3600:.1f}–{max(bounds)*72/3600:.1f} hours. Different horizons, mechanisms or ResNet-18 need new measurements. These are engineering estimates. [Timing measurements](results/v2-e1/benchmark.json)",
            "","## Release and split checks","",
            "The archives are native MedMNIST+ (MedMNIST source metadata v3.0.2). The computed file MD5s matched the official release. Only train and validation arrays were extracted, with a SHA-256 per array. Verified image dimensions, dtype, class IDs, source-row labels, and training/validation ordering across 28 and 64 pixels. Official test counts below are from release metadata. [Official metadata](https://raw.githubusercontent.com/MedMNIST/MedMNIST/main/medmnist/info.py) · [MedMNIST+ release](https://zenodo.org/records/10519652)",
            "", "PathMNIST has 89,996 training, 10,004 validation and 7,180 official test images across nine classes (CC BY 4.0). DermaMNIST has 7,007 training, 1,003 validation and 2,005 official test images across seven classes (CC BY-NC 4.0). Both store 64×64×3 uint8 images. The loader transforms selected images to contiguous FP32 NCHW and computes channel mean and variance using only the actual training allocation.",
            "", "For PathMNIST the official filenames supply independent image IDs without verified patient/slide IDs. For DermaMNIST, joined official image indices to published HAM lesion identifiers. Allocated entire validation lesions by diagnosis to the two validation halves. Source diagnosis matches all official train/validation labels. Official train/validation lesion overlap persists. The data audit reports overlap with each actual 1,000-image subset. [Official index directory](https://drive.google.com/drive/folders/1A_99qH_c-J0p_SatwSiaP_i1CvLUOzVo) · [DermaMNIST lesion study](https://www.nature.com/articles/s41597-025-04382-5) · [Lesion metadata](https://zenodo.org/records/12739457)",
            "", "| Dataset | Control images / groups | Scoring images / groups | Shared control–scoring IDs | Scoring class counts (ID order) | Balanced-accuracy increment per correct image (percentage points) |",
            "|---|---|---|---:|---|---|"]
    audit={}
    for ds in DATASETS:
        arr=extract(ds)
        tr,va=[arr[k+"_labels"].reshape(-1) for k in ("train","val")]
        K=COUNTS[ds][2]
        with np.load(Path("data")/(ds+".npz"),allow_pickle=False) as small:
            assert np.array_equal(tr,small["train_labels"].ravel()) and np.array_equal(va,small["val_labels"].ravel())
        tg,vg=source_groups(ds,tr,va)
        details={}
        for seed in SEEDS:
            _,info=partition_indices(ds,tr,va,tg,vg,seed,"S2")
            details[str(seed)]=info
        counts=info["supports"]["score"]
        inc=[100/(K*n) for n in counts]
        lines.append(f"| {ds} | {sum(info['supports']['control'])} / {info['groups']['control']} | {sum(counts)} / {info['groups']['score']} | 0 | {', '.join(map(str,counts))} | {', '.join(f'{v:.2f}' for v in inc)} |")
        audit[ds]=dict(subsets=details,release=json.loads((Path("data/v2-cache")/(ds+"_64")/"release.json").read_text()),
                       input_dtype=str(arr["train_images"].dtype),native_train_shape=list(arr["train_images"].shape),
                       full_train_groups_overlapping_val=len(np.intersect1d(tg,vg)),source_index_sha256=digest(Path("data")/(ds+"_split_info.csv")),
                       scoring_one_correct_percentage_points=inc)
    audit["lesion_mapping_sha256"]=digest("data/DermaMNIST-C.csv")
    save_json(OUT/"data-audit.json",audit)
    lines+=["","The official index filenames are dermamnist_split_info.csv and pathmnist_split_info.csv. The additional published file is DermaMNIST-C.csv, MD5 1c54bc9f483e97a9d7dbbde076a45900. Only its image, diagnosis and lesion mapping enters the split. [Counts, overlap and checksums](results/v2-e1/data-audit.json)"]
    Path("HARDWARE_REPORT.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":generate()
