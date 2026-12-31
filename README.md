<p align="center">
  <img src="assets/SpecRUA Logo.svg" width="70%" alt="SpecRUA Logo" />
</p>

# SpecRUA: Speculative Robot-Use Agents 🚀

[![Paper](https://img.shields.io/badge/Paper-arXiv-orange)](https://arxiv.org/abs/2612.14929)
[![Blog](https://img.shields.io/badge/Blog-SpecRUA-blue)](https://lamda-effml.github.io/blogs/specrua/)

This is the official implementation of the paper [SpecRUA: Speculative Robot-Use Agents](https://arxiv.org/abs/2612.14929), where we introduce a parallel speculation framework tailored to physical embodied agents named ***SpecRUA*** (_Speculative Robot-Use Agents_) 🚀.


## 📣 News

- `[2026/12/31]` We release the code!
- `[2026/12/09]` We release our 📄 [paper](https://arxiv.org/abs/2612.14929) on arXiv!
- `[2026/12/09]` We publish our 🌐 [blog post](https://lamda-effml.github.io/blogs/specrua/).


## 📖 What is SpecRUA?

**SpecRUA** (_Speculative Robot-Use Agents_) is a novel framework for accelerating robot-use agents (RUAs), where a large language model (LLM) operates a robot through a multi-turn loop of reasoning, tool calls, and actions. Unlike digital agents, a physical agent can neither act before verification nor observe before execution. SpecRUA therefore uses a fast local drafter to overlap speculative work with both the reasoning of the target LLM and the robot execution, while every physical action is still committed by the target. SpecRUA reduces the end-to-end latency by **up to 19.0%** and the output tokens of the target LLM by **up to 20.3%**, with comparable task success rates.


## 💻 Getting Started

### Installation

#### 1. Set up the agent and simulators

```bash
git clone https://github.com/LAMDA-effML/SpecRUA.git
cd SpecRUA
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
python -m specrua.ora.orchestrator.ora_gpu_setup --env libero --env robotwin --cuda-arch 8.0
```

The installer sets up both simulators, cuRobo, SAM3, and Contact-GraspNet under `~/.local/share/specrua/gpu` and writes local paths to `.env`. Add `--dry-run` to preview the steps or `--prefix` to choose a directory outside the checkout.

#### 2. Set up the local drafter

Skip this step for `baseline`. Keep the agent environment active and install vLLM in a separate environment.

```bash
uv venv --python 3.11 .venv-qwen
uv pip install --python .venv-qwen/bin/python --torch-backend cu128 \
    vllm==0.19.0 transformers==4.57.6
```

The first speculative run downloads `Qwen3.6-35B-A3B-FP8` unless `QWEN_MODEL` points to a local snapshot.

### Run an episode

Export `DEEPSEEK_API_KEY` before running either example. The agent sends prompts and observations to DeepSeek Flash via the official API. API checks and model requests incur charges.

Run one episode at a time from the repository root.

```bash
source .venv/bin/activate
export QWEN_PYTHON="$PWD/.venv-qwen/bin/python"
export CUDA_VISIBLE_DEVICES=0,1

# LIBERO-Pro
python run.py --env libero_pro --task libero_goal_swap/0 --mode full

# RoboTwin 2.0
python run.py --env robotwin --task click_bell --mode full
```


## 🔬 How SpecRUA Works

Since each action changes the state of the physical world, we view an RUA episode as a sequence of stages separated by actions. The SpecRUA framework combines two key components:

<div align="center">

![SpecRUA Overview](assets/overview.png)
*Overview of SpecRUA: read-only speculation within a stage and action speculation between stages.*

</div>


### (i) Read-only Speculation 🔍

Within a stage, while the target reasons on the current observation, the drafter predicts the read-only tool calls that the target is likely to need and executes them in advance, thereby reducing the query rounds of the target.

- **Speculative Grounding** → Locates the task-relevant objects in the background at phase boundaries (i.e., episode start and after a failed action), saving sequential perception rounds of the target.
- **Grasp Planning Prefetch** → Runs the grasp planner on a newly localized object in advance, hiding its execution behind the reasoning of the target.
- **Validation & Delivery** → Discards outdated or duplicated results and appends the remaining measurements to the next request of the target, so the drafter never delays the target.


### (ii) Action Speculation 🦾

Between stages, while the robot executes an action, the drafter prepares the follow-up queries and completes them on the actual new observation. Our key insight is that deciding *what to query* does not require the new observation.

- **Pre-grasp Draft** → Selects one feasible grasp candidate as an unexecuted draft, which the target can adopt, edit, or ignore.
- **Placement Preparation** → Prepares the placement queries during robot execution, then completes them on the new observation with a local physical check and delivers the end-effector positions to the target.

Together, these components reduce the end-to-end latency by **19.0%** on LIBERO-Pro and **17.8%** on RoboTwin, and cut the output tokens of the target by **20.3%** and **19.4%**, respectively. Since every delivered result is either an actual measurement or an unexecuted draft, a misprediction requires no rollback, and every physical action is still committed by the target.


## 📝 Citation

If you find our SpecRUA useful for your research, please star our project and cite our work.

```bibtex
@article{arXiv'26:specrua,
  title   = {SpecRUA: Speculative Robot-Use Agents},
  author  = {Yu-Yang Qian and Xinghao Xie and Yuanbo Yang and Lanxiang Hu and Shaoxiong Duan and Hao Zhang and Peng Zhao},
  journal = {ArXiv preprint},
  volume  = {arXiv:2612.14929},
  year    = {2026}
}
```



<div align="center">

⭐ Star us on GitHub and cite our paper if you find this project helpful!

</div>
