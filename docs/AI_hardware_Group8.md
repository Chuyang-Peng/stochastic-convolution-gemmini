# University of Virginia
## Department of Electrical and Computer Engineering

**Course:** ECE 6380 - AI Hardware  
**Semester:** Fall 2026  
**Proposal Deadline:** November 10, 2026 — 11:59 PM  
**Submission:** Team repository URL on Canvas; proposal in the repository's `docs/` folder.

# AI Hardware Project Proposal

## 1. Project Title

**Evaluating Stochastic Convolution for Event-Based Vision Using Gemmini**

**Team:** Group 8  
**Members:** [Chuyang Peng], [Chengzhang Luo], [Bill Zhou]  
**Repository:** https://github.com/Mircea-s-classes/ai-hardware-2026-project-proposal-group-8

## 2. Platform Selection

We select **open-source AI accelerators**, specifically **Gemmini**. Gemmini provides a configurable matrix-multiplication accelerator, open hardware source code, and cycle-accurate simulation [1]. These features let us establish a conventional fixed-point baseline and study an alternative arithmetic design without requiring a physical FPGA for the initial experiments.

We will use Gemmini to run the baseline convolution workload. We will design a stochastic-computing (SC) kernel separately and evaluate it using the same inputs, weights, and output scaling. Full integration of the SC kernel into Gemmini is a stretch goal because its multi-cycle arithmetic would require changes to timing and control.

## 3. Problem Definition

Event-camera data can support fast visual perception, but extracting motion features still requires substantial computation. SCIMITAR demonstrates a tracking pipeline that uses spatiotemporal Gabor filters and accelerates convolution with stochastic computing and compute-in-memory hardware [2].

Our project focuses on the convolution kernel used in this type of feature extraction. We will test whether SC offers a useful hardware-cost versus accuracy tradeoff for sparse event inputs. The main challenge is that simpler arithmetic may require longer processing streams and additional number-generation and counting hardware. We will measure these costs rather than assume an efficiency improvement.

## 4. Technical Objectives

1. Run a fixed-point convolution baseline on Gemmini and match an integer software reference on at least 1,000 dot-product test cases, using accumulator widths that avoid overflow.
2. Implement and verify a signed SC kernel with stream lengths of *16, 32, 64, and 128 samples.
3. Evaluate at least 100 nonempty event-data patches using five random seeds per SC configuration. Target a normalized root-mean-square error of 10% or less for at least one configuration, relative to the RMS of the integer reference outputs.
4. Compare cycle counts and synthesized hardware cost at documented parallelism and clock constraints. Report all tested configurations, including those that miss the error target.
5. Provide scripts and documentation that reproduce the baseline, verification results, and comparison plots.

## 5. Methodology

### Data and convolution workload

We will use recorded event data from the public Birds dataset linked by the SCIMITAR repository [3]. Events will be grouped into short time bins and converted to a documented ternary representation: -1, 0, or +1. We will begin with a small spatial filter and three time bins. Larger filters and additional motion directions will be evaluated after the initial implementation works.

Filter coefficients will be quantized to signed 6-bit values and held constant across implementations. Gemmini will receive these values in an 8-bit container, with 32-bit accumulation. We will save selected patches and coefficients as a shared test set. The preprocessing rules, time-bin duration, and quantization scale will be recorded.

### Gemmini baseline

We will first run a small Gemmini matrix-multiplication example. We will then reshape convolution patches into matrix operands and execute the equivalent fixed-point workload. Python/NumPy will provide floating-point and integer reference results. Verilator-based cycle-accurate simulation will measure the baseline's load, compute, and store cycles. Host preprocessing time will be reported separately.

### Stochastic kernel

We will write a bit-level software model followed by a synthesizable RTL implementation. Pseudorandom number generators will encode weight magnitudes as stochastic streams; separate sign handling will support negative weights and event polarities. Products will be accumulated with binary counters so that the initial design avoids OR-based approximate-addition error.

The kernel will expose binary input and output interfaces for comparison with the fixed-point workload. We will verify zero inputs, signed arithmetic, reset behavior, and agreement between the RTL and the bit-level model. Random seeds and generator sharing will be documented.

### Evaluation and scope

We will measure numerical error, filter response maps, peak-location differences, and processing cycles. Stream length will be varied to show the accuracy-latency tradeoff. The complete SC implementation cost will include its generators, counters, and control logic.

For hardware-cost comparisons, we will synthesize SC and fixed-point kernels with matching dimensions and parallelism for the same target. A ternary-input add/subtract baseline will prevent attributing savings solely to removing unnecessary general-purpose multipliers. Gemmini system-cycle results and kernel-only synthesis results will be labeled separately. Power estimates will be included only if a consistent estimation flow is available.

The core deliverable is a Gemmini baseline plus a verified SC kernel and comparison. FPGA deployment, direct integration into Gemmini, and a complete object-tracking demonstration are extensions after the core work.

## 6. Expected Deliverables

- A working Gemmini baseline and convolution test program.
- The SC software model, RTL kernel, and verification testbench.
- Event-data preprocessing and benchmark scripts.
- Error, latency, and hardware-resource comparison tables and plots.
- A recorded-data demonstration showing input events and filter responses.
- One team GitHub repository containing the proposal, setup instructions, results, final report, and presentation slides.

## 7. Team Responsibilities

Assignments below will be finalized when the team members are confirmed.

| Name | Role | Responsibilities |
| --- | --- | --- |
| [Chengzhang Luo] | Workload and evaluation | Prepare event data and filters; implement numerical references; analyze error and response maps. |
| [Bill Zhou] | Gemmini baseline | Set up Gemmini/Chipyard; map convolution to matrix multiplication; collect cycle measurements. |
| [Chuyang Peng] | SC hardware | Implement the stream generators and arithmetic; verify RTL; synthesize the comparison kernels. |

All members will contribute to integration, documentation, and presentations.

## 8. Timeline and Milestones

Weeks are relative to the project start; presentation and submission dates will follow the current Canvas schedule.

| Week | Milestone | Deliverable |
| --- | --- | --- |
| 1 | Finalize scope and tool access | Completed proposal; running Gemmini example; selected data patches. |
| 2 | Establish references | Fixed-point Gemmini workload and SC software model. |
| 3 | Present preliminary results | Midterm slides; initial error-versus-stream-length plots. |
| 4 | Verify SC hardware | RTL kernel and passing comparison testbench. |
| 5 | Complete benchmarking | Synthesis reports, cycle results, and response-map comparisons. |
| 6 | Package final work | Demo, final report, presentation, and documented GitHub submission. |

## 9. Resources Required

We need a Linux workstation or server with sufficient resources to build Gemmini/Chipyard, the RISC-V toolchain, Verilator, and Python/NumPy. We also need an RTL simulator and a synthesis flow for both comparison kernels. The synthesis target and tool versions will be fixed during initial setup. Recorded event data will support the core experiments; a physical event camera and FPGA board are optional for extensions.

## 10. References

1. UC Berkeley, **Gemmini**: source code, setup instructions, and architecture documentation. https://github.com/ucb-bar/gemmini
2. W. Romaszkan et al., **SCIMITAR: Stochastic Computing In-Memory In-Situ Tracking ARchitecture for Event-Based Cameras**, IEEE TCAD, vol. 43, no. 11, pp. 4214-4225, 2024. https://doi.org/10.1109/TCAD.2024.3448227
3. UCLA NanoCAD Lab, **SCIMITAR code and dataset links**. https://github.com/nanocad-lab/scimitar
