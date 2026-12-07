# DASH: Dual-stage prompting for Bias Mitigation and Support-Aware Adaptation in Heterophilous Few-Shot Node Classification

<div align="center">
  <img src="figs/framework.svg" alt="framework" width="80%"/>
  <p><b></b>framework</p>
</div>

Heterophilous graphs, where connected nodes often belong to different classes, pose distinct challenges to both pre-training and downstream adaptation in few-shot node classification. In pre-training, aggregating heterophilous neighborhoods may
introduce semantic bias into node representations, causing cross-view consistency learning to align both intrinsic node semantics and heterophily-induced bias. At the adaptation stage, existing methods do not fully exploit the limited yet reliable task semantics provided by labeled support samples. To address these challenges, we first analyze the limitations of conventional pre-training and adaptation paradigms under heterophily, and then propose DASH, a Dual-stage prompting framework for biAs mitigation and Support-aware adaptation in Heterophilous few-shot node classification. For pretraining, Neighborhood Bias Prompts are introduced to estimate and mitigate neighborhood bias before GNN encoding.  For downstream adaptation, Support-aware Prompts generate query-specific prompts from support prototypes according to query–class relevance. Extensive experiments on eight datasets demonstrate the effectiveness of DASH and its key components.

## Data

Datasets are stored under `data/`. PyTorch Geometric reuses an existing
processed dataset and downloads it automatically when the requested dataset is
not available.

## Training

Run one dataset at a time:

```bash
python train.py --dataset chameleon
```

The default configuration is `configs/dash.yaml`. Checkpoints and results are
written to `checkpoints/<dataset>/` and `results/<dataset>/`. The training
script uses the default CUDA device when available and falls back to CPU
otherwise.
