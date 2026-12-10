# When Accuracy Hides Delayed Generalization

This repository accompanies the AMI manuscript. Its class monitor asks whether a model recognizes a class consistently in training while recall on a separate control set remains low. A third, scoring set measures when that class catches up. The study also tests whether a brief increase in weight decay at a warning helps. [Paper](output/pdf/ami2027.pdf) · [LaTeX source](manuscript/ami2027.tex)

## Reproduce the paper from recorded measurements

Run the following from the repository root on macOS or Linux. The recorded environment used Python 3.13.5. The analysis uses the bundled observations and runs on a CPU. Tectonic is needed only for PDF compilation. [Pinned Python environment](requirements.txt) · [Standalone TeX instructions](manuscript/README.md)

~~~sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py figure1
python reproduce.py paper --pdf
python -m unittest discover -v
~~~

`figure1` replays the class alarm in order using training and control confusion counts. It independently computes overall balanced accuracy from all nine scoring classes, checks the plotted per-class counts at every observation and locates the first three qualifying checks. In the example, the overall target is 78.83%. The average reaches 79.72%, 80.88% and 82.02% at steps 500, 600 and 700. At step 700 the model recognizes 276 of 438 normal colon lining images (63.01%). The class criterion requires three readings at or above 75%. Training onset is 600, the warning is at 800, scoring onset is 1,500 and scoring confirmation is 1,700. This gives a 900-step delay and a 700-step warning lead. The command also applies a five-check criterion to both recall curves as an exploratory comparison for this run. [Onsets, confirmations and delays under both rules](results/path-class-replication/figure1-streak-length.csv)

`paper` regenerates both TeX result fragments, the three published figures, the per-class counts at overall confirmation and the transfer alarm timing table. Its inputs are the included audited outcomes and per-check observations. The PDF is written to `output/pdf/ami2027.pdf`. Omit `--pdf` to regenerate the inputs alone. PDF metadata and rendering can depend on the local TeX installation. To verify an untouched download on macOS, run `shasum -a 256 -c SHA256SUMS` before rebuilding.

For RQ2, `paper` also compares the registered three-check rule with an exploratory five-check rule for mucus and normal colon lining. It recomputes when training and scoring first sustained 75% recall for each of the eight seed pairs at standard and enlarged initialization. A seed counts for a class only when training reached the target first at both scales. [Run-level onsets and delays](results/path-class-replication/cohort-streak-events.csv) · [Paired counts and delay summaries](results/path-class-replication/cohort-streak-summary.json)

## Find the data behind each comparison

| Comparison | Registration | Recorded outcomes |
|---|---|---|
| Whole-model fit and generalization, scarce and full data | [E1 design](experiments/v2-e1/DESIGN.md) | [Scarce settings](results/v2-e1/scarce/settings.csv), [full settings](results/v2-e1/full/settings.csv) |
| Class delays and warnings on fresh seed pairs | [Class replication](experiments/path-class-replication/DESIGN.md) | [Events](results/path-class-replication/class-events.csv), [alarms](results/path-class-replication/alarms.csv), [per-check curves](results/path-class-replication/class-curves.csv) |
| Matched weight-decay pulses, including untriggered pairs | [Fresh mucus study](experiments/path-mucus-phase2/DESIGN.md) | [Enrollment opportunities](results/path-mucus-phase2/opportunities.csv), [paired outcomes](results/path-mucus-phase2/class-outcomes.csv), [decision](results/path-mucus-phase2/decision.json) |
| Policy comparisons, transfer and ablations | [Policies and enrollment](experiments/coverage-matrix/POLICIES.md) | [Transfer outcomes](results/coverage-matrix/transfer-outcomes.csv), [paired contrasts](results/coverage-matrix/paired-contrasts.csv), [ablations](results/coverage-matrix/ablation-outcomes.csv), [compute](results/coverage-matrix/compute.csv), [failed attempts](results/coverage-matrix/failure-summary.json) |

The [trajectory index](evidence/index.csv) maps each included physical run or continuation to a gzip-compressed JSON-lines file. Each line is one complete observation, in optimizer-step order. It retains the training, control and scoring counts, optimizer measurements and timings recorded for that run. A physical trajectory can serve more than one paired comparison. Use the registration and outcome tables for denominators. A missing event time means that the criterion was unobserved by the budget. A signed delay of zero means both streaks began at the same check. Historical discovery and fresh confirmation have separate registrations.

The archive contains aggregate measurements. The original integrity records include hashes for observations and checkpoints. The trajectory index lists how many source observations were verified against those earlier hashes during packaging. The distribution has its own file checksums. The release includes the final error message, run ID and timing for failed expansion attempts. Images and model checkpoints are obtained or regenerated locally for training.

## Repeat training

The reported machine was a Mac Studio with an Apple M3 Ultra, 32 CPU cores, 80 GPU cores and 256 GB of unified memory. Training used macOS 27.2.1, PyTorch 2.9.1, torchvision 0.24.1, Apple MPS, FP32 and contiguous channel-first images. Single-run elapsed time and parallel queue time measure different costs. Recorded wall-clock times are machine-specific. The registered training configurations select MPS. The data loaders extract training and validation arrays. Only training data and the control split may drive a warning or intervention. The official tests remain sealed.

### Figure 1 and the Phase 1 baselines

With the environment above activated, fetch the official 64-pixel PathMNIST release and source index, then train Figure 1 from initialization. The fetcher verifies the release checksums. The run uses 1,000 training images, standard initialization, seed 214 and 5,000 optimizer steps. It writes checkpoints under `runs/reproduction/` and checks the resulting curves against the published observations. [Source URLs and checksums](archives.json) · [Fixed baseline configurations](experiments/path-class-replication/manifest.json)

~~~sh
python fetch.py pathmnist_64.npz pathmnist_split_info.csv
python reproduce.py train-figure
~~~

For the registered scarce and full CNN cohorts, also prepare DermaMNIST and its lesion grouping metadata. The historical scarce-data decision and the investigator's subsequent full-data extension have separate records. The full-data launcher uses the worker count measured for the reported Mac Studio. [Full-data registration](experiments/coverage-matrix/full.json)

~~~sh
python fetch.py dermamnist_64.npz dermamnist_split_info.csv DermaMNIST-C.csv
python -m v2.study dry-run --group all
python -m v2.study run --group scarce
python -m v2.matrix_full
python -m v2.class_study run
~~~

### Matched mucus interventions

Create a fresh study directory to give the rerun its own enrollment, branch checkpoints, costs and decision. The helper copies the registered starting design, verified sources and required historical controls. Use the same activated virtual environment there. The registered rule determines whether to open the reserve. Eligible branches use the same parent checkpoint and minibatch order at each dose. Both triggered and untriggered cells enter the treatment comparison. [Alarm, branching and decision rules](experiments/path-mucus-phase2/DESIGN.md)

~~~sh
python reproduce.py new-mucus ../mucus-rerun
cd ../mucus-rerun
python fetch.py pathmnist_64.npz pathmnist_split_info.csv
python -c "from v2.data import extract; extract('pathmnist', 64)"
python -m v2.mucus_study run
python -m v2.mucus_report
~~~

### Whole-model policies, transfer and ablations

From the repository root, prepare the four medical benchmarks at both resolutions and the CIFAR-10 training batches. This command downloads the official inputs and verifies the hashes, labels and grouping metadata. CIFAR-10 uses its native 32-pixel images. The policy command reads the registered settings, checks their hashes and runs them sequentially. `--list` lists the physical IDs without loading data. The example runs the tuned fixed policy for transfer setting P2 on seed 101. [Transfer design](experiments/coverage-matrix/TRANSFER_ADDENDUM.md) · [Registered configurations](experiments/coverage-matrix/transfer.json)

~~~sh
python -m v2.matrix_inputs --fetch-missing
python reproduce.py policy transfer --list
python reproduce.py policy transfer --id 915de4aa9ed1c6ebd768
~~~

Use the stage names `screen`, `calibration`, `selection`, `transfer`, `ablation` and `timing` with `--all` to replay their complete frozen configuration lists. Shared configurations reuse their completed run. Results and resumable checkpoints are written under `runs/reproduction/coverage-matrix/`. The supplied summaries document the original evaluation, including censored runs and failed attempts. Keeping paper reconstruction and fresh training outputs in separate directories preserves the original measurements.
