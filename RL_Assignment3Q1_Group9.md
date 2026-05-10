

## Evaluating Reinforcement
## Learning Agents
## Parameters, Metrics & Visualisation Techniques
A comprehensive study note on how to systematically measure
and interpret the performance of an RL agent.

Reinforcement LearningEvaluating RL Agents
## Contents
1   Introduction to Reinforcement Learning4
2   Why Evaluate an RL Agent?4
## 3   General Evaluation Framework4
3.1    Evaluation vs. Training Environments .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .5
4   Key Evaluation Parameters and Metrics5
4.1    Cumulative / Total Reward per Episode   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .5
4.1.1Definition   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .5
4.1.2Note  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .5
4.1.3Plot   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .6
4.2    Average Reward (Mean Evaluation Return)   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .6
4.2.1Definition   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .6
4.2.2Note  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .6
4.2.3Plot   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .7
4.3    Episode Length  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .7
4.3.1Definition   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .7
4.3.2Note  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .7
4.3.3Plot   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .7
4.4    Policy Loss    .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .7
4.4.1Definition   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .7
4.4.2Note  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .7
4.4.3Plot   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .8
4.5    Value / Critic Loss   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .8
4.5.1Definition   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .8
4.5.2Note  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .8
4.5.3Plot   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .8
4.6    Entropy of the Policy  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .8
4.6.1Definition   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .8
4.6.2Note  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .8
4.6.3Plot   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .9
4.7    Explained Variance  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .9
4.7.1Definition   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .9
4.7.2Note  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .9
4.7.3Plot   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .9
4.8    KL Divergence (Approximate)  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .9
4.8.1Definition   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .9
4.8.2Note  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .9
4.8.3Plot   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   10
4.9    Success Rate / Win Rate .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   10
4.9.1Definition   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   10
4.9.2Note  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   10
4.9.3Plot   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   10
4.10  Sample Efficiency  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   10
4.10.1  Definition   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   10
4.10.2  Note  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   10
## 1

Reinforcement LearningEvaluating RL Agents
4.10.3  Plot   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   10
4.11  Generalisation / Transfer Performance   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   11
4.11.1  Definition   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   11
4.11.2  Note  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   11
4.11.3  Plot   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   11
4.12  Stability and Variance   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   11
4.12.1  Definition   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   11
4.12.2  Note  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   11
4.12.3  Plot   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   12
4.13  Discounted Reward  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   12
4.13.1  Definition   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   12
4.13.2  Note  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   12
4.13.3  Plot   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   12
4.14  Convergence Rate .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   13
4.14.1  Definition   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   13
4.14.2  Note  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   13
4.14.3  Plot   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   13
4.15  Robustness    .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   14
4.15.1  Definition   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   14
4.15.2  Note  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   14
4.15.3  Plot   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   15
4.16  Policy Consistency   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   15
4.16.1  Definition   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   15
4.16.2  Note  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   16
4.16.3  Plot   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   16
4.17  Time Complexity  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   16
4.17.1  Definition   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   16
4.17.2  Note  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   16
4.17.3  Plot   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   16
4.18  Space Complexity  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   17
4.18.1  Definition   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   17
4.18.2  Note  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   17
4.18.3  Plot   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   18
4.19  Sensitivity to Hyperparameters   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   18
4.19.1  Definition   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   18
4.19.2  Note  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   19
4.19.3  Plot   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   19
4.20  Safety Metrics  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   19
4.20.1  Definition   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   19
4.20.2  Note  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   20
4.20.3  Plot   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   20
5   Summary Table of Parameters22
## 6   Comprehensive Python Plotting Guide23
6.1    Multi-seed Learning Curve with Confidence Band   .  .  .  .  .  .  .  .  .  .  .  .  .  .   23
6.2    TensorBoard Integration   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   23
6.3    Box Plot of Final Performance Across Seeds   .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .   24
## 2

Reinforcement LearningEvaluating RL Agents
7   Best Practices for RL Evaluation24
## 8   Conclusion25
## References25
## 3

Reinforcement LearningEvaluating RL Agents
1    Introduction to Reinforcement Learning
Reinforcement Learning (RL) is a branch of machine learning in which an agent learns
to make sequential decisions by interacting with an environment.  At every time step t,
the agent observes a state s
t
∈ S, selects an action a
t
∈ A, receives a scalar reward r
t
## ,
and transitions to a new state s
t+1
.  The agent’s goal is to learn a policy π(a | s) that
maximises the expected cumulative (discounted) return:
## G
t
## =
## ∞
## X
k=0
γ
k
r
t+k+1
,  γ ∈ [0, 1)(1)
where γ  is the  discount  factor  that controls how much the agent values future rewards
relative to immediate ones.
Key Components of an RL System
-  Agent — the decision-maker that learns the policy.
-  Environment — everything the agent interacts with.
-  State s — a representation of the current situation.
-  Action a — a choice made by the agent.
-  Reward r — a scalar feedback signal.
-  Policy π — the strategy mapping states to actions.
## •  Value Function V
π
(s) — expected return from state s under π.
2    Why Evaluate an RL Agent?
Training an RL agent is only half the story.  Evaluation answers the critical questions:
-  Is the agent actually learning, or merely memorising?
-  How quickly does it converge, and is that fast enough?
-  Is the learned policy stable, or does it oscillate?
-  Does the agent generalise to unseen states?
-  How does it compare against a baseline or prior work?
Without rigorous evaluation, it is impossible to trust, improve, or deploy an RL agent.
Evaluation also guides hyper parameter tuning and architecture selection.
Important:  RL evaluation is inherently stochastic.  A single run can be misleading.
Best practice is to average results over multiple random seeds (typically 5–10) and
report mean ± standard deviation or inter-quartile range.
## 3    General Evaluation Framework
A standard RL evaluation pipeline consists of the following stages:
## 4

Reinforcement LearningEvaluating RL Agents
-  Training Phase — agent interacts with the environment, collects experience, and
updates its parameters.
-  Evaluation Phase — at fixed intervals, the agent’s policy is frozen and tested for
N  episodes; metrics are recorded.
-  Final  Testing  —  after  training,  the  best  checkpoint  is  evaluated  on  held-out  or
unseen environments.
-  Statistical  Analysis  —  results  are  averaged  over  seeds;  confidence  intervals  are
computed.
-  Visualisation — plots are generated to communicate learning dynamics and final
performance.
3.1    Evaluation vs. Training Environments
It is good practice to evaluate on environments separate from those used during training,
particularly when assessing generalisation.  Many benchmarks (e.g. Procgen,  OpenAI
Gym with different seeds) explicitly separate train and test distributions.
4    Key Evaluation Parameters and Metrics
The following parameters are the most widely used to evaluate the quality and behaviour
of an RL agent.  Each subsection provides a definition, mathematical formulation where
applicable, and guidance on visualisation.
4.1    Cumulative / Total Reward per Episode
## 4.1.1    Definition
The episode reward is the sum of all rewards collected by the agent from the start to
the end of a single episode:
## R
ep
## =
## T
## X
t=0
r
t
## (2)
It is the most direct measure of how well the agent is performing the task.  A consistently
increasing episode reward across training indicates the agent is learning.
## 4.1.2    Note
Episode reward tells us the agent’s raw performance on the task without discounting.  It
is environment-specific:  in a game, it might correspond to the score; in a robot task, it
might reflect the negative distance to a goal.  High variance in episode reward can signal
instability or stochastic dynamics.
## 5

Reinforcement LearningEvaluating RL Agents
## 4.1.3    Plot
-  Line  plot  of  episode  reward  vs.  training  episode  (or  environment  steps).   Use  a
smoothed curve (e.g. rolling mean over 50–100 episodes) alongside the raw signal.
-  Shaded region representing ±1 standard deviation across multiple seeds.
-  Box plot per evaluation checkpoint to show the distribution.
import  numpy as np
import  matplotlib.pyplot  as plt
# rewards: list of  episode  rewards  across  training
rewards = np.array(rewards)
window   = 50
smooth   = np.convolve(rewards , np.ones(window)/window , mode=’
valid ’)
plt.figure(figsize =(9, 4))
plt.plot(rewards , alpha =0.3,  color=’steelblue ’, label=’Raw  reward
## ’)
plt.plot(range(window -1, len(rewards)), smooth ,
color=’steelblue ’, lw=2, label=f’Rolling  mean ({ window })
## ’)
plt.xlabel(’Episode ’)
plt.ylabel(’Total  Reward ’)
plt.title(’Episode  Reward  over  Training ’)
plt.legend ()
plt.tight_layout ()
plt.savefig(’episode_reward.png’, dpi =150)
plt.show()
Listing 1:  Plotting episode reward with rolling mean (Python / Matplotlib)
4.2    Average Reward (Mean Evaluation Return)
## 4.2.1    Definition
The mean evaluation return is computed by running the current policy (with exploita-
tion only, i.e. ε = 0 or deterministic policy) for N  evaluation episodes and averaging the
returns:
## ̄
## R =
## 1
## N
## N
## X
i=1
## R
## (i)
ep
## (3)
## 4.2.2    Note
Unlike training reward (which is contaminated by exploration noise), the mean evalua-
tion return cleanly measures the quality of the learned  policy.  It is the standard metric
for  comparing  different  algorithms  or  hyper-parameter  configurations.   A  higher
## ̄
R  at
convergence indicates better performance.
## 6

Reinforcement LearningEvaluating RL Agents
## 4.2.3    Plot
-  Line plot of
## ̄
R at each evaluation checkpoint vs. training steps.
-  Error  bars  or  shaded  bands  showing  standard  deviation  across N  evaluation
episodes and across random seeds.
-  Horizontal dashed line representing a baseline or random policy reward for refer-
ence.
## 4.3    Episode Length
## 4.3.1    Definition
Episode length L
ep
is the number of time steps from episode start to termination:
## L
ep
## = T
end
## − T
start
## (4)
## 4.3.2    Note
Episode length has different interpretations depending on the task.  In a survival task (e.g.
CartPole), longer episodes mean better performance—the agent has learned to balance for
longer.  In a goal-reaching task (e.g. maze), shorter episodes are better—the agent reaches
the goal faster.  Tracking episode length alongside reward disambiguates confusing reward
signals.
## 4.3.3    Plot
-  Line plot of mean episode length vs. training step.
-  Histogram of episode lengths at a given training checkpoint.
-  Dual-axis plot combining reward and episode length.
## 4.4    Policy Loss
## 4.4.1    Definition
In policy-gradient methods, the policy loss (also called the actor loss) is the objective
being maximised or minimised by the policy network.  For REINFORCE it is:
## L
π
## =−E
π
## [logπ
θ
(a| s)· G
t
## ](5)
For PPO (Proximal Policy Optimisation):
## L
clip
## =−E
h
min
## 
r
t
## (θ)
## ˆ
## A
t
,  clip(r
t
## (θ), 1−ε, 1+ε)
## ˆ
## A
t
## i
## (6)
## 4.4.2    Note
A decreasing policy loss does not always mean improving performance—it reflects gradient
descent  on  the  surrogate  objective.   However,  extreme  spikes  or  a  diverging  loss  signal
## 7

Reinforcement LearningEvaluating RL Agents
training instability.  Monitoring policy loss is essential for debugging and confirming that
updates are well-behaved.
## 4.4.3    Plot
-  Line plot of policy loss vs. gradient update step.
-  Use log scale on the y-axis if the loss varies by several orders of magnitude.
-  Side-by-side plot with value loss for a holistic view.
## 4.5    Value / Critic Loss
## 4.5.1    Definition
The value loss (critic loss) measures how well the value function V
φ
(s) approximates the
true return.  A common formulation uses the mean-squared error:
## L
## V
## =E
## 
## (V
φ
## (s
t
## )− G
t
## )
## 2
## 
## (7)
## 4.5.2    Note
A  well-trained  critic  produces  accurate  value  estimates,  which  in  turn  produce  lower-
variance advantage estimates and more stable policy updates.  A persistently high value
loss  means  the  critic  is  a  poor  predictor—possibly  due  to  a  learning  rate  mismatch  or
insufficient network capacity.
## 4.5.3    Plot
-  Line plot of value loss vs. update step.
-  Scatter  plot  of  predicted V (s)  vs.  actual  return G
t
(should  cluster  around  the
diagonal y = x for a good critic).
4.6    Entropy of the Policy
## 4.6.1    Definition
Policy entropy measures the randomness (exploration) in the agent’s action distribution:
H(π(·| s)) =−
## X
a∈A
π(a| s) logπ(a| s)(8)
## 4.6.2    Note
High entropy means the agent is exploring broadly; low entropy means it has committed to
a near-deterministic policy.  A healthy training curve typically shows entropy decreasing
gradually as the agent converges. A sudden collapse in entropy early in training (premature
convergence) is a red flag and often leads to suboptimal policies.  Many algorithms (e.g.
SAC, PPO) include an entropy bonus to encourage exploration.
## 8

Reinforcement LearningEvaluating RL Agents
## 4.6.3    Plot
-  Line plot of mean policy entropy vs. training step.
-  Overlay with reward to correlate exploration and performance.
## 4.7    Explained Variance
## 4.7.1    Definition
Explained variance quantifies how well the value function explains the variance in actual
returns:
## EV = 1−
Var(G
t
## − V
φ
## (s
t
## ))
Var(G
t
## )
## (9)
A value of 1 indicates a perfect critic; 0 means it does no better than predicting the mean;
negative values indicate the critic is actively harmful.
## 4.7.2    Note
Explained  variance  is  a  more  interpretable  diagnostic  than  raw  value  loss.   It  directly
answers ”how much of the return variation does the critic capture?” Values above 0.8 are
generally considered good.  Values near 0 or negative warrant investigation of the critic
architecture or learning rate.
## 4.7.3    Plot
-  Line  plot  of  explained  variance  vs.  training  step,  with  a  dashed  reference  line  at
## EV = 0.
-  Correlation scatter plot:  predicted value vs. actual return.
4.8    KL Divergence (Approximate)
## 4.8.1    Definition
The KL divergence between the old and updated policy measures how much the policy
changes per update:
## D
## KL
## (π
θ
old
## ∥π
θ
## ) =E
## 
log
π
θ
old
(a| s)
π
θ
(a| s)
## 
## (10)
In PPO an approximate KL is computed as: ≈
## 1
## 2
## E[(r
t
## (θ)− 1)
## 2
## ].
## 4.8.2    Note
KL divergence acts as a trust-region diagnostic.  If it exceeds a threshold (often 0.02–0.05),
the policy update is too large, risking instability.  PPO’s clipping mechanism is designed
to  keep  KL  small.   Plotting  KL  helps  verify  that  updates  stay  within  the  trust  region
throughout training.
## 9

Reinforcement LearningEvaluating RL Agents
## 4.8.3    Plot
-  Line plot of approximate KL vs. update step.
-  Add a horizontal threshold line (e.g. 0.02) to visually flag violations.
## 4.9    Success Rate / Win Rate
## 4.9.1    Definition
For  goal-conditioned  or  game-based  environments,  the success  rate  is  the  fraction  of
evaluation episodes in which the agent achieved the goal:
## Success Rate =
Number of successful episodes
## N
eval
## (11)
## 4.9.2    Note
Episode reward alone can be misleading if partial credit is awarded.  Success rate provides
a binary, task-level measure.  For competitive games, it becomes a win rate against a fixed
opponent or self-play.  Combined with reward,  success rate distinguishes an agent that
learns how to complete the task from one that only learns to collect partial reward.
## 4.9.3    Plot
-  Line plot of success rate vs. training step.
-  Bar chart comparing success rates of different algorithms at the end of training.
## 4.10    Sample Efficiency
## 4.10.1    Definition
Sample efficiency measures how many environment interactions (steps or episodes) an
agent needs to reach a target performance level R
## ∗
## :
Steps to R
## ∗
= min
## 
t :
## ̄
## R(t)≥ R
## ∗

## (12)
## 4.10.2    Note
In real-world tasks (robotics, healthcare), data collection is expensive.  A sample-efficient
algorithm learns from fewer interactions. Sample efficiency is the primary reason off-policy
algorithms (e.g. SAC, DQN with replay) often outperform on-policy ones (PPO, A2C) in
low-data regimes.  When comparing algorithms, always plot reward vs. environment steps
(not wall-clock time) to fairly assess sample efficiency.
## 4.10.3    Plot
-  Learning curve:  mean reward vs. total environment steps for multiple algorithms
on the same axes.
## 10

Reinforcement LearningEvaluating RL Agents
-  Area under the curve (AUC) as a scalar summary of cumulative performance
over the training budget.
## 4.11    Generalisation / Transfer Performance
## 4.11.1    Definition
Generalisation measures the agent’s performance on unseen test environments (different
seeds, levels, or tasks) after training:
## ∆
gen
## =
## ̄
## R
train
## −
## ̄
## R
test
## (13)
A small ∆
gen
indicates good generalisation.
## 4.11.2    Note
RL agents are notoriously susceptible to over-fitting the training environment’s specific
random seeds, layouts, or textures.  Benchmarks like Procgen and NetHack are specifically
designed to expose this. Generalisation performance is a key consideration when deploying
RL agents in open-world or safety-critical settings.
## 4.11.3    Plot
-  Bar chart comparing train vs. test reward.
-  Learning curves on both train and test environments simultaneously.
4.12    Stability and Variance
## 4.12.1    Definition
Stability is assessed by measuring the variance in performance across multiple random
seeds:
σ
## R
## =
v
u
u
t
## 1
## K− 1
## K
## X
k=1
##  
## ̄
## R
k
## −
## ̄
## R
## 
## 2
## (14)
where K is the number of seeds and
## ̄
## R
k
is the final mean return for seed k.
## 4.12.2    Note
An  algorithm  with  high  mean  reward  but  high  variance  is  unreliable—in  some  runs  it
succeeds, in others it catastrophically fails.  Stability is crucial for real-world deployment.
Catastrophic forgetting (sudden drops in reward mid-training) is also a stability concern.
The  inter-quartile  mean  (IQM)  is  a  robust  alternative  to  mean  reward  for  comparing
stability across seeds.
## 11

Reinforcement LearningEvaluating RL Agents
## 4.12.3    Plot
-  Learning curves with shaded bands (±1σ or IQR).
-  Violin plot or box plot of final rewards across seeds for each algorithm.
-  Reliability diagram (from rliable library):  probability of improvement vs. perfor-
mance threshold.
## 4.13    Discounted Reward
## 4.13.1    Definition
The discounted cumulative reward is the weighted sum of future rewards where re-
wards further in the future are exponentially down-weighted by a discount factor γ ∈ [0, 1):
## G
γ
t
## =
## ∞
## X
k=0
γ
k
r
t+k+1
= r
t+1
+ γr
t+2
+ γ
## 2
r
t+3
## +···(15)
When γ → 1 the agent is far-sighted;  when γ → 0 the agent is myopic and only cares
about the immediate reward.
## 4.13.2    Note
Discounted  reward  is  the  canonical  optimisation  objective  in  most  RL  algorithms.   It
elegantly models the trade-off between immediate and long-term payoffs.  Practically, it
also ensures the infinite-horizon sum converges.  The choice of γ is a hyper-parameter that
strongly influences agent behaviour:  a lower γ yields faster but potentially short-sighted
learning, while a higher γ demands the agent plan further ahead, typically requiring more
training.  Comparing discounted rewards across runs reveals whether the agent is learning
to be genuinely farsighted or merely collecting easy short-term rewards.
## 4.13.3    Plot
-  Line plot of discounted return G
γ
t
per episode vs. training step, alongside the undis-
counted episode reward for comparison.
-  Sensitivity plot: discounted reward vs. γ value, run for different γ ∈{0.9, 0.95, 0.99, 0.999}
to visualise the effect of the discount factor.
-  Bar  chart  comparing  final  discounted  returns  for  different  algorithms  or  hyper-
parameter settings.
import  numpy as np
import  matplotlib.pyplot  as plt
def  discounted_return(rewards , gamma =0.99):
G, returns = 0, []
for r in  reversed(rewards):
G = r + gamma * G
returns.insert(0, G)
return  returns [0]    # discounted  return  for  the  full  episode
## 12

Reinforcement LearningEvaluating RL Agents
# disc_rewards: list of per -episode  discounted  returns
disc_rewards = np.array(disc_rewards)
window = 50
smooth = np.convolve(disc_rewards , np.ones(window)/window , mode=’
valid ’)
plt.figure(figsize =(9, 4))
plt.plot(disc_rewards , alpha =0.3,  color=’darkorange ’, label=’Raw’
## )
plt.plot(range(window -1, len(disc_rewards)), smooth ,
color=’darkorange ’, lw=2, label=f’Rolling  mean ({ window
## })’)
plt.xlabel(’Episode ’); plt.ylabel(r’Discounted  Return$G_t^\
gamma$ ’)
plt.title(r’Discounted  Reward  over  Training ($\gamma =0.99$)’)
plt.legend (); plt.tight_layout ()
plt.savefig(’discounted_reward.png’, dpi =150)
Listing 2:  Computing and plotting discounted reward per episode
## 4.14    Convergence Rate
## 4.14.1    Definition
Convergence rate quantifies how quickly an RL algorithm reaches a near-optimal or
stable policy.  A common operationalisation is the number of training steps (or episodes)
required for the evaluation return to first exceed and remain above a threshold R
## ∗
## :
## T
conv
= min
## 
t :
## ̄
## R(τ )≥ R
## ∗
∀ τ ≥ t

## (16)
A smaller T
conv
indicates faster convergence.
## 4.14.2    Note
Convergence rate is especially important when training is computationally expensive or
when deployment timelines are tight.  Two algorithms may achieve the same final perfor-
mance, but one that converges in half the steps is clearly preferable in practice.  Conver-
gence can also be assessed qualitatively by examining the slope  of the learning curve —
a steep early rise followed by a flat plateau is the hallmark of rapid, stable convergence.
Algorithms that oscillate without settling are said to have poor convergence  even if they
occasionally reach high reward.
## 4.14.3    Plot
-  Learning curve (reward vs. steps) with a horizontal dashed line at the convergence
threshold R
## ∗
and a vertical marker at T
conv
## .
-  Multi-algorithm overlay:  plot convergence curves for several algorithms on the
same axes to directly compare speed.
-  Bar chart of T
conv
across algorithms or seeds, with error bars.
## 13

Reinforcement LearningEvaluating RL Agents
import  numpy as np
import  matplotlib.pyplot  as plt
threshold = 195.0            # e.g. CartPole  solved  threshold
smoothed   = np.convolve(rewards , np.ones (20)/20, mode=’valid ’)
# First  episode  where  smoothed  reward  stays  >= threshold
conv_step = None
for i in  range(len(smoothed) - 20):
if all(smoothed[i:i+20]  >= threshold):
conv_step = i
break
plt.figure(figsize =(9, 4))
plt.plot(smoothed , color=’seagreen ’, lw=2, label=’Smoothed  reward
## ’)
plt.axhline(threshold , color=’red’, ls=’--’, label=f’Threshold  ({
threshold })’)
if  conv_step:
plt.axvline(conv_step , color=’purple ’, ls=’:’, lw=2,
label=f’Convergence @ step {conv_step}’)
plt.xlabel(’Episode ’); plt.ylabel(’Reward ’)
plt.title(’Convergence  Rate  Visualisation ’)
plt.legend (); plt.tight_layout ()
plt.savefig(’convergence_rate.png’, dpi =150)
Listing 3:  Finding and annotating the convergence point on a learning curve
## 4.15    Robustness
## 4.15.1    Definition
Robustness  measures  how  well  a  trained  policy  maintains  its  performance  when  sub-
jected  to  perturbations  —  noise  in  observations,  changes  in  environment  dynamics,  or
entirely unseen conditions:
## Robustness Score =
## ̄
## R
perturbed
## ̄
## R
clean
## (17)
A score close to 1.0 indicates the agent is highly robust; a score near 0 indicates it breaks
down under perturbation.
## 4.15.2    Note
An  agent  that  performs  well  only  on  the  exact  environment  it  was  trained  on  is  brit-
tle  and  unsafe  to  deploy.   Robustness  evaluation  exposes  this  weakness.   Perturbations
can include:  observation noise (Gaussian noise on states),  action noise (random action
injection),  parameter  shifts  (changing  mass,  friction,  or  gravity  in  physics  simulators),
and adversarial attacks.  Robustness is non-negotiable in safety-critical domains such as
autonomous driving, surgical robotics, and industrial control.
## 14

Reinforcement LearningEvaluating RL Agents
## 4.15.3    Plot
-  Bar chart of mean reward under different perturbation levels (e.g. noise σ ∈{0, 0.1, 0.2, 0.5}).
-  Heatmap:  performance vs. perturbation type × perturbation magnitude.
-  Radar / spider chart:  performance across multiple perturbation categories simul-
taneously.
import  numpy as np
import  matplotlib.pyplot  as plt
noise_levels = [0.0, 0.05, 0.1, 0.2, 0.5]
mean_rewards , std_rewards = [], []
for  sigma in  noise_levels:
ep_rewards = []
for _ in  range (20):             # 20  evaluation  episodes  per
noise  level
obs , done , total = env.reset(), False , 0
while  not  done:
noisy_obs = obs + np.random.normal(0, sigma , obs.
shape)
action = agent.predict(noisy_obs)
obs , r, done , _ = env.step(action)
total  += r
ep_rewards.append(total)
mean_rewards.append(np.mean(ep_rewards))
std_rewards.append(np.std(ep_rewards))
plt.figure(figsize =(8, 4))
plt.errorbar(noise_levels , mean_rewards , yerr=std_rewards ,
fmt=’-o’, capsize=5, color=’crimson ’, label=’Mean
reward ’)
plt.xlabel(’Observation  Noise$\\ sigma$ ’); plt.ylabel(’Mean
## Episode  Reward ’)
plt.title(’Robustness  to  Observation  Noise’)
plt.legend (); plt.tight_layout ()
plt.savefig(’robustness.png’, dpi =150)
Listing 4:  Evaluating robustness under increasing observation noise
## 4.16    Policy Consistency
## 4.16.1    Definition
Policy consistency measures how deterministic and repeatable the agent’s action selec-
tion is across repeated observations of the same state.  For a stochastic policy π
θ
(a| s), a
common measure is the action-selection variance:
## Consistency(s) = 1− H(π
θ
(·| s)) = 1 +
## X
a
π
θ
(a| s) logπ
θ
(a| s)(18)
## 15

Reinforcement LearningEvaluating RL Agents
High consistency (→ 1) means the policy is near-deterministic at state s; low consistency
(→ 0) means it is highly random.
## 4.16.2    Note
In safety-critical or human-facing applications,  an unpredictable agent is unacceptable.
Policy consistency ensures that given the same situation, the agent always (or almost al-
ways) takes the same action, making it interpretable and trustworthy.  Consistency should
increase as training progresses — a mature policy becomes more confident.  However, a
policy that becomes consistent too early may have prematurely converged to a suboptimal
strategy.
## 4.16.3    Plot
-  Line plot of mean policy entropy (inversely related to consistency) vs. training step,
showing the decrease towards determinism.
-  Action probability histogram at a fixed state across different training checkpoints
to show how the distribution sharpens over time.
-  Heatmap of action probabilities across sampled states at convergence.
## 4.17    Time Complexity
## 4.17.1    Definition
Time complexity in RL evaluation refers to the computational resources — primarily
wall-clock time and training steps per second — required by the algorithm to learn
or to execute a policy.  Training throughput is often measured as:
## Throughput =
Total environment steps
Wall-clock time (seconds)
## (steps/sec)(19)
## 4.17.2    Note
As RL algorithms scale to complex environments, training time becomes a practical bot-
tleneck.  An algorithm that achieves the same reward in half the wall-clock time is strictly
preferable when compute budgets are fixed.  Time complexity is influenced by:  the com-
plexity of the policy/value network, the frequency of gradient updates, replay buffer sam-
pling strategies, and parallelism (number of environments run simultaneously).  Reporting
training time alongside reward curves is essential for fair algorithm comparison.
## 4.17.3    Plot
-  Line plot of reward vs. wall-clock time (in addition to reward vs. steps) to expose
real-world computational cost.
-  Bar chart of mean steps-per-second for different algorithms or batch sizes.
-  Scatter plot:  training time vs. final performance across hyper-parameter configu-
rations (Pareto frontier plot).
## 16

Reinforcement LearningEvaluating RL Agents
import  time
import  numpy as np
import  matplotlib.pyplot  as plt
step_counts , wall_times , rewards_log = [], [], []
start_time = time.time()
for  episode  in  range(num_episodes):
ep_reward , steps = run_episode(env , agent)
total_steps  += steps
step_counts.append(total_steps)
wall_times.append(time.time() - start_time)
rewards_log.append(ep_reward)
## # Throughput
throughput = np.diff(step_counts) / np.diff(wall_times)
fig , axes = plt.subplots(1, 2, figsize =(12, 4))
axes [0]. plot(wall_times , rewards_log , color=’teal’)
axes [0]. set_xlabel(’Wall -clock  Time (s)’); axes [0]. set_ylabel(’
## Episode  Reward ’)
axes [0]. set_title(’Reward  vs. Wall -clock  Time’)
axes [1]. plot(throughput , color=’darkorange ’)
axes [1]. set_xlabel(’Episode ’); axes [1]. set_ylabel(’Steps / Second
## ’)
axes [1]. set_title(’Training  Throughput ’)
plt.tight_layout ()
plt.savefig(’time_complexity.png’, dpi =150)
Listing 5:  Measuring and logging training throughput
## 4.18    Space Complexity
## 4.18.1    Definition
Space complexity refers to the memory footprint of the RL algorithm at both training
time and inference time.  Key quantities include:
## M
total
## = M
params
## + M
buffer
## + M
obs
## (20)
where M
params
is  the  memory  for  network  weights, M
buffer
is  the  replay  buffer  size  (for
off-policy methods), and M
obs
is the memory for storing batches of observations.
## 4.18.2    Note
In resource-constrained settings — embedded systems, edge devices, or mobile robots —
memory is a hard constraint.  Large replay buffers (e.g. DQN uses up to 10
## 6
transitions)
can  require  gigabytes  of  RAM.  At  inference  time,  the  policy  network  must  fit  on  the
## 17

Reinforcement LearningEvaluating RL Agents
target  hardware.   Space  complexity  analysis  informs  decisions  about  network  pruning,
quantisation,  and  buffer  management  strategies.   It  is  also  relevant  for  comparing  on-
policy algorithms (no replay buffer, low memory) vs. off-policy ones (large replay buffer,
high memory but better sample efficiency).
## 4.18.3    Plot
-  Bar chart comparing peak RAM usage across different algorithms or buffer sizes.
-  Line  plot  of  memory  usage  vs.  training  step  (to  detect  memory  leaks  or  gradual
accumulation).
-  Stacked bar chart breaking memory into components:  model parameters, replay
buffer, and activations.
import  tracemalloc
import  matplotlib.pyplot  as plt
tracemalloc.start ()
memory_usage = []
for  episode  in  range(num_episodes):
run_episode(env , agent)
current , peak = tracemalloc.get_traced_memory ()
memory_usage.append(current / 1024**2)    # convert  to MB
tracemalloc.stop()
plt.figure(figsize =(9, 4))
plt.plot(memory_usage , color=’slateblue ’, lw =1.5)
plt.xlabel(’Episode ’); plt.ylabel(’Memory  Usage (MB)’)
plt.title(’RAM  Consumption  During  Training ’)
plt.tight_layout ()
plt.savefig(’space_complexity.png’, dpi =150)
Listing 6:  Profiling memory usage during training with tracemalloc
4.19    Sensitivity to Hyperparameters
## 4.19.1    Definition
Hyperparameter  sensitivity  measures  how  much  an  algorithm’s  performance  varies
as a function of its hyperparameter values.  It can be quantified using the performance
range across a grid search:
## Sensitivity
h
= max
λ∈Λ
## ̄
R(λ)− min
λ∈Λ
## ̄
## R(λ)(21)
where Λ is the set of tested values for hyperparameter h (e.g. learning rate, γ, batch size).
## 18

Reinforcement LearningEvaluating RL Agents
## 4.19.2    Note
An algorithm with high hyperparameter sensitivity is brittle — it only works well for a
narrow range of values, making it difficult to apply to new problems without extensive
tuning.   Low  sensitivity  means  the  algorithm  is  robust  and  easy  to  use  out-of-the-box.
Key  hyperparameters  to  analyse  include:   learning  rate α,  discount  factor γ,  entropy
coefficient,  clip  range  (PPO),  and  replay  buffer  size.   Understanding  sensitivity  guides
hyper-parameter search strategies (e.g. Bayesian optimisation vs. grid search).
## 4.19.3    Plot
-  Line plot of final mean reward vs. single hyperparameter value (one curve per hy-
perparameter).
-  Heatmap: reward as a function of two hyperparameters simultaneously (e.g. learning
rate × batch size).
-  Parallel coordinates plot:  each axis is a hyperparameter; each line is a configura-
tion, coloured by final reward.
import  numpy as np
import  matplotlib.pyplot  as plt
import  seaborn  as sns
learning_rates = [1e-4, 3e-4, 1e-3, 3e-3]
gammas           = [0.90, 0.95, 0.99,  0.999]
# results[i][j] = mean  final  reward  for lr[i], gamma[j]
results = np.array(results)    # shape (4, 4)
plt.figure(figsize =(7, 5))
sns.heatmap(results ,
xticklabels =[str(g) for g in  gammas],
yticklabels =[str(lr) for lr in  learning_rates],
annot=True , fmt=’.1f’, cmap=’YlGnBu ’,
cbar_kws ={’label ’: ’Mean  Final  Reward ’})
plt.xlabel(r’Discount  Factor$\gamma$ ’)
plt.ylabel(’Learning  Rate$\\ alpha$ ’)
plt.title(’Hyperparameter  Sensitivity  Heatmap ’)
plt.tight_layout ()
plt.savefig(’hyperparam_sensitivity.png’, dpi =150)
Listing 7:  Heatmap of final reward over a learning rate x gamma grid
## 4.20    Safety Metrics
## 4.20.1    Definition
Safety  metrics  quantify  the  frequency  and  severity  of  unsafe  or  constraint-violating
actions taken by the agent during training or deployment.  Common formulations include:
## Constraint Violation Rate =
Number of unsafe steps
Total steps
## (22)
## 19

Reinforcement LearningEvaluating RL Agents
## Cost =
## T
## X
t=0
c
t
,  c
t
## ∈{0, 1}(23)
where c
t
=  1  if  the  action  at  step t  violates  a  safety  constraint.   Constrained  RL  (e.g.
Constrained  Policy  Optimisation,  CPO)  optimises  reward  subject  to  a  constraint  that
E[Cost]≤ d for a predefined budget d.
## 4.20.2    Note
In real-world RL applications — autonomous vehicles, medical dosing, power grid control,
robotic surgery — unsafe actions can have irreversible consequences.  Safety metrics are
therefore first-class evaluation criteria, often more important than reward.  A high-reward
but unsafe agent is completely undeployable.  Safety evaluation must cover both training
time (how often is the agent unsafe while learning?)  and deployment time (does the final
policy ever violate constraints?).  Safe RL is an active research area specifically addressing
this challenge.
## 4.20.3    Plot
-  Dual-axis line plot: episode reward (left y-axis) and constraint violation rate (right
y-axis) vs. training step, to reveal the reward-safety trade-off.
-  Bar chart of total cost accumulated during training across different algorithms.
-  Scatter  plot:   final  mean  reward  vs.  mean  cost  for  multiple  algorithms  (Pareto
frontier of performance vs. safety).
-  Cumulative  cost  curve:  cumulative  violations  over  time,  with  a  dashed  budget
line.
import  numpy as np
import  matplotlib.pyplot  as plt
# episode_rewards  and  episode_costs: lists  collected  during
training
episode_rewards = np.array(episode_rewards)
episode_costs    = np.array(episode_costs)
episodes          = np.arange(len(episode_rewards))
window = 50
smooth_r = np.convolve(episode_rewards , np.ones(window)/window ,
mode=’valid ’)
smooth_c = np.convolve(episode_costs ,    np.ones(window)/window ,
mode=’valid ’)
x          = range(window -1, len(episode_rewards))
fig , ax1 = plt.subplots(figsize =(10, 5))
color_r = ’steelblue ’
ax1.set_xlabel(’Episode ’)
ax1.set_ylabel(’Episode  Reward ’, color=color_r)
ax1.plot(x, smooth_r , color=color_r , lw=2, label=’Reward ’)
## 20

Reinforcement LearningEvaluating RL Agents
ax1.tick_params(axis=’y’, labelcolor=color_r)
ax2 = ax1.twinx()
color_c = ’crimson ’
ax2.set_ylabel(’Constraint  Violations ’, color=color_c)
ax2.plot(x, smooth_c , color=color_c , lw=2, ls=’--’, label=’
## Violations ’)
ax2.tick_params(axis=’y’, labelcolor=color_c)
fig.suptitle(’Reward  vs. Safety  Constraint  Violations ’, fontsize
## =13)
lines1 , labels1 = ax1.get_legend_handles_labels ()
lines2 , labels2 = ax2.get_legend_handles_labels ()
ax1.legend(lines1 + lines2 , labels1 + labels2 , loc=’lower  right’)
plt.tight_layout ()
plt.savefig(’safety_metrics.png’, dpi =150)
Listing 8:  Tracking and plotting safety constraint violations during training
## 21

Reinforcement LearningEvaluating RL Agents
5    Summary Table of Parameters
Table 1:  Summary of RL evaluation parameters, their purpose, and recommended plots.
ParameterWhat it measuresRecommended plot
Episode RewardTask    performance    per
episode
Line plot + rolling mean
Mean Eval Return    Clean policy qualityLine   plot   +   confidence
band
Episode LengthTime to terminationLine plot, histogram
Policy LossPolicy gradient objective    Line   plot   (log   scale   op-
tional)
Value/Critic
## Loss
Critic accuracyLine plot, scatter (pred vs
actual)
Policy EntropyExploration levelLine plot overlaid with re-
ward
ExplainedVari-
ance
Critic explanatory power    Line plot with EV = 0 ref-
erence
KL DivergencePolicy update sizeLine plot with threshold
Success/Win
## Rate
Goal completion fraction    Line plot, bar chart
Sample EfficiencySteps to target rewardMulti-algo learning curves,
## AUC
GeneralisationTrain vs. test gapBar  chart,   dual  learning
curves
## Stability   /   Vari-
ance
Consistency across seedsViolin/boxplot,IQM
curve
DiscountedRe-
ward
Long-term vs. short-term
balance
Line    plot,  γ-sensitivity
plot
Convergence Rate    Speed   to   reach   target
performance
Annotated  learning  curve,
bar chart
RobustnessPerformance  under  per-
turbation
Error-bar  plot,   heatmap,
radar chart
PolicyConsis-
tency
Determinism   of   action
selection
Entropy decay curve, prob.
histogram
Time ComplexityWall-clock   /   computa-
tional cost
Reward vs. time, through-
put bar chart
Space ComplexityMemory footprintRAM line plot, stacked bar
chart
## Hyperparameter
## Sensitivity
Performance  range  over
HP grid
Heatmap,  parallel  coordi-
nates
Safety MetricsFrequency  of  unsafe  ac-
tions
## Dual-axisreward/viola-
tion plot
## 22

Reinforcement LearningEvaluating RL Agents
## 6    Comprehensive Python Plotting Guide
6.1    Multi-seed Learning Curve with Confidence Band
import  numpy as np
import  matplotlib.pyplot  as plt
# rewards_all: shape (num_seeds , num_episodes)
rewards_all = np.array(rewards_all)
mean_r = rewards_all.mean(axis =0)
std_r   = rewards_all.std(axis =0)
steps   = np.arange(len(mean_r))
fig , ax = plt.subplots(figsize =(10, 5))
ax.plot(steps , mean_r , color=’royalblue ’, lw=2, label=’Mean
reward ’)
ax.fill_between(steps , mean_r  - std_r , mean_r + std_r ,
alpha =0.25 ,  color=’royalblue ’, label=r’$\pm 1\
sigma$ ’)
ax.axhline(y=random_baseline , color=’gray’, ls=’--’, label=’
Random  baseline ’)
ax.set_xlabel(’Training  Episode ’, fontsize =12)
ax.set_ylabel(’Mean  Episode  Reward ’, fontsize =12)
ax.set_title(’Learning  Curve (5  seeds)’, fontsize =14)
ax.legend ()
plt.tight_layout ()
plt.savefig(’learning_curve.png’, dpi =150)
Listing 9:  Plotting mean reward across seeds with shaded standard deviation
6.2    TensorBoard Integration
from  torch.utils.tensorboard  import  SummaryWriter
writer = SummaryWriter(log_dir=’runs/experiment_1 ’)
for  episode  in  range(num_episodes):
# ... run  episode  ...
writer.add_scalar(’Train/EpisodeReward ’,   ep_reward ,   episode
## )
writer.add_scalar(’Train/EpisodeLength ’,   ep_length ,   episode
## )
writer.add_scalar(’Loss/PolicyLoss ’,       policy_loss ,
episode)
writer.add_scalar(’Loss/ValueLoss ’,         value_loss ,
episode)
writer.add_scalar(’Metrics/Entropy ’,       entropy ,
episode)
writer.add_scalar(’Metrics/KLDivergence ’, approx_kl ,
episode)
writer.add_scalar(’Metrics/ExplainedVar ’, exp_var ,
episode)
## 23

Reinforcement LearningEvaluating RL Agents
writer.close()
# Launch: tensorboard  --logdir=runs
Listing 10:  Logging metrics to TensorBoard during training
6.3    Box Plot of Final Performance Across Seeds
import  matplotlib.pyplot  as plt
# final_rewards: dict  mapping  algorithm  name  -> list of final
rewards
algorithms = list(final_rewards.keys())
data         = [final_rewards[alg] for  alg in  algorithms]
fig , ax = plt.subplots(figsize =(8, 5))
bp = ax.boxplot(data , patch_artist=True , notch=True ,
boxprops=dict(facecolor=’lightsteelblue ’, color=’
navy’),
medianprops=dict(color=’red’, lw=2))
ax.set_xticklabels(algorithms , fontsize =11)
ax.set_ylabel(’Final  Episode  Reward ’, fontsize =12)
ax.set_title(’Algorithm  Stability  Across  Random  Seeds’, fontsize
## =13)
plt.tight_layout ()
plt.savefig(’stability_boxplot.png’, dpi =150)
Listing 11:  Comparing algorithm stability with box plots
7    Best Practices for RL Evaluation
-  Use multiple random seeds.  Always run at least 5 seeds and report aggregate
statistics.  A single run can be exceptionally lucky or unlucky.
-  Separate training and evaluation.  Freeze the policy during evaluation episodes
and disable exploration noise.
-  Report  both  mean  and  spread.   Mean  reward  alone  hides  variance.   Always
accompany it with standard deviation, IQR, or confidence intervals.
-  Use  environment  steps,  not  wall-clock  time,  for  the  x-axis  when  comparing
sample efficiency across algorithms.
-  Compare against meaningful baselines:  random policy, human performance, or
prior state-of-the-art methods.
-  Log everything.  Use TensorBoard or Weights & Biases to track all metrics in real
time during training.
-  Evaluate  generalisation.   Test  on  unseen  seeds  or  environments  to  confirm  the
policy has not merely memorised the training scenario.
## 24

Reinforcement LearningEvaluating RL Agents
-  Smooth  carefully.   Smoothing  helps  readability,  but  always  show  the  raw  signal
(semi-transparent) to reveal true variability.
## 8    Conclusion
Evaluating a reinforcement learning agent requires a multifaceted approach that goes be-
yond simply monitoring episode reward. The twenty parameters documented here—spanning
reward signals, loss diagnostics, exploration behaviour, computational cost, and safety—together
form a comprehensive evaluation toolkit aligned with both academic benchmarking and
real-world deployment requirements.
The first group of metrics (cumulative reward, average reward, discounted reward, episode
length, success rate) measures raw task performance.  The second group (policy loss, value
loss, explained variance, KL divergence, entropy, policy consistency ) provides diagnostic
insight  into  the  internal  health  of  the  learning  process.   The  third  group  (convergence
rate,  sample  efficiency,  stability,  generalisation,  robustness,  hyperparameter  sensitivity )
captures the practical qualities that determine whether an algorithm is usable beyond the
lab. Finally, time complexity, space complexity, and safety metrics address the engineering
and ethical constraints of real deployments.
Effective visualisation — through learning curves, heatmaps, box plots, dual-axis plots,
and Pareto scatter plots — makes these insights accessible, reproducible, and communi-
cable to both technical and non-technical audiences.
By applying this framework systematically and following the best practices outlined above,
one can rigorously assess, compare, and ultimately trust the performance of any RL agent.
## References
-  Sutton, R. S., & Barto, A. G. (2018).  Reinforcement Learning:  An Introduction (2nd
ed.).  MIT Press.
-  Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms.  arXiv:1707.06347.
-  Haarnoja, T., et al. (2018).  Soft Actor-Critic.  arXiv:1801.01290.
-  Agarwal, R., et al. (2021). Deep Reinforcement Learning at the Edge of the Statistical
Precipice.  NeurIPS 2021.
-  OpenAI Gym: https://gymnasium.farama.org
-  Stable-Baselines3: https://stable-baselines3.readthedocs.io
## 25