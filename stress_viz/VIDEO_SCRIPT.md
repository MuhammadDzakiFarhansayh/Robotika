# Demo video — narration script (videos/demo_video.mp4, 3:38)

The video is silent with on-screen text. Record this narration (about 130 words/min, ~470 words)
and mux it with:
```bash
ffmpeg -i videos/demo_video.mp4 -i voice.m4a -c:v copy -c:a aac -shortest videos/demo_video_voice.mp4
```
Upload to YouTube (public or unlisted) and put the link in the report (abstract + README).

| Time | Visual | Narration |
|---|---|---|
| 0:00–0:08 | Title | "We present station keeping of a BlueROV2 underwater robot under unknown ocean currents, comparing sliding mode control with deep reinforcement learning." |
| 0:08–0:28 | Problem | "The robot has six degrees of freedom and eight thrusters that saturate and respond with a lag. It must hold position and heading at five metres depth while an unknown current pushes it, and its drag and added mass are uncertain. The controller only sees position error, attitude error and velocities, and outputs eight thruster commands. We measure steady-state error, tilt, thrust, chattering and success rate." |
| 0:28–0:48 | Model | "The simulator follows Fossen's equations with quaternions. The current enters through the relative velocity in the damping and added-mass terms. Parameters and the thruster model come from the validated BlueROV2 benchmark of von Benzon and colleagues. It is a Gymnasium environment, so both controllers use exactly the same interface." |
| 0:48–1:08 | SMC + DOB | "The classical controller is a sliding mode controller. A model-based term cancels the known dynamics, and a boundary layer replaces the sign function to avoid chattering. A nonlinear disturbance observer estimates the current force online, so the switching gain can be small. Stability follows from a Lyapunov argument." |
| 1:08–1:28 | SAC | "The learning controller is Soft Actor-Critic. The policy outputs a wrench that goes through the same thruster allocation. We add the integral of the error and the previous action to the observation, randomise current, drag and added mass, and train with a curriculum from no current to constant current, using three seeds." |
| 1:28–1:40 | Experiments | "Both controllers are tested on the same four scenarios with the same twenty seeds, plus a stress test on current speed and sensor noise." |
| 1:40–2:00 | 3D clip (0.3 m/s) | "Here is the same episode for both. On the left, SMC with observer converges to the target with smooth thrust, but because only four degrees of freedom are controlled, the vehicle tilts. On the right, SAC reaches the tolerance faster but stays ten to twenty centimetres off and uses much more thrust." |
| 2:00–2:15 | Benchmark 1 | "Over twenty seeds, SMC with observer reaches sub-millimetre to millimetre error, while SAC settles with a six to seventeen centimetre offset. The six-degree-of-freedom SMC succeeds in every scenario." |
| 2:15–2:27 | Benchmark 2 | "SAC also needs two to six times more thrust and its commands chatter far more." |
| 2:27–2:45 | Stress: current | "Beyond the design range of 0.3 metres per second, SAC degrades smoothly but fails: its success drops to zero at 0.6. The four-degree-of-freedom SMC keeps position but tilts over. The six-degree-of-freedom SMC holds up to 0.6 metres per second." |
| 2:45–3:00 | Stress: noise | "With sensor noise, SMC loses some accuracy, about one centimetre at four centimetres of noise. SAC keeps its accuracy, but its thrust triples." |
| 3:00–3:20 | 3D clip (stress) | "In this stress episode, with a 0.5 metre per second varying current and noise, SMC stays on target while SAC is pushed away and tilts strongly." |
| 3:20–3:38 | Conclusion | "In summary, the observer-based sliding mode controller is more accurate, more efficient and more robust, while SAC works without a model but does not extrapolate beyond its training. Future work: six-DOF and recurrent policies, residual learning on top of SMC, and tests on a real BlueROV2. Thank you." |
