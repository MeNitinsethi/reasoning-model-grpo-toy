# Reasoning Model with GRPO (Toy) (Project 28)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeNitinsethi/reasoning-model-grpo-toy/blob/main/notebook.ipynb)

## The layman story
A student practising maths tries the same question eight different ways. The teacher does not grade against a fixed answer key alone; she compares the eight attempts with each other — better-than-average attempts are encouraged, worse ones discouraged. That group comparison is the heart of Group Relative Policy Optimisation (GRPO), the reinforcement-learning method used to train modern reasoning models. This project shrinks it to a size you can run and read in minutes.

**Why is it used?** Reasoning models must explore many solution paths and learn from which paths reach correct answers. GRPO avoids training a separate value/critic network by using the group's own mean and standard deviation as the baseline, which saves memory and simplifies training.

**Where else is it usable?** Code generation with unit-test rewards, maths and logic tutoring, tool-use agents, and any setting where several sampled attempts can be scored automatically.

**How Nitin can explain he worked on it:** "I implemented GRPO from scratch on arithmetic reasoning tasks: group sampling, reward shaping for correctness and brevity, group-relative advantages, a clipped surrogate objective with a KL penalty to a reference policy, and I tracked reward and strategy shift over training."

## Architecture
- Tasks: addition/multiplication prompts at three difficulty levels.
- Policy: softmax over four reasoning strategies (direct, decompose, count, guess) per difficulty state; the environment executes the chosen strategy with difficulty-dependent success rates and step costs.
- GRPO update: sample a group per prompt, reward = correctness + brevity bonus - step cost, advantage = (reward - group mean) / (group std + eps), clipped ratio objective over inner epochs, KL penalty to the frozen reference policy.
- Honest scope: strategy success rates are a transparent simulator so the learning signal is visible; the GRPO maths itself is the real algorithm.

## Run it
```bash
pip install -r requirements.txt
python src/demo.py
python -m unittest discover -s tests -v
```
Offline, no paid APIs, standard library plus NumPy only.

## Inspiration credit
Topic inspired by the Instagram @jaggs.hq "30 AI Projects" list, credited as reference only. All code and explanations are original; no third-party code was copied.
