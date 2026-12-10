<p align="center">
  <img src="assets/SpecRUA Logo.svg" width="70%" alt="SpecRUA Logo" />
</p>

# SpecRUA: Speculative Robot-Use Agents 🚀

[![Paper](https://img.shields.io/badge/Paper-arXiv-orange)](https://arxiv.org/abs/2612.14929)
[![Blog](https://img.shields.io/badge/Blog-SpecRUA-blue)](https://lamda-effml.github.io/blogs/specrua/)

This is the official implementation of the paper **SpecRUA: Speculative Robot-Use Agents**, where we introduce a parallel speculation framework tailored to physical embodied agents named ***SpecRUA*** (_Speculative Robot-Use Agents_) 🚀.


## 💻 Code

The code of SpecRUA **will be released soon**. Stay tuned! 🔥


## 📖 What is SpecRUA?

**SpecRUA** (_Speculative Robot-Use Agents_) is a novel framework for accelerating robot-use agents (RUAs), where a large language model (LLM) operates a robot through a multi-turn loop of reasoning, tool calls, and actions. Unlike digital agents, a physical agent can neither act before verification nor observe before execution. SpecRUA therefore uses a fast local drafter to overlap speculative work with both the reasoning of the target LLM and the robot execution, while every physical action is still committed by the target. SpecRUA reduces the end-to-end latency by **up to 19.0%** and the output tokens of the target LLM by **up to 20.3%**, with comparable task success rates.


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
