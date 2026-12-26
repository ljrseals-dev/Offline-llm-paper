# Edits from the submitted draft (review before publishing)

1. Q4 size in 4.1 said ~170 GB, contradicting Table 1. Now ~336 GB nominal, ~400 GB practical Q4_K_M.
2. KTransformers computes routed experts on the CPU; it does not stream them to the GPU by prefetch. Section 4.1 and Figure 4 corrected.
3. RAM recommendations were smaller than the weights (e.g. 336 GB on 256 GB). Raised in Table 1, the decision matrix and the flowchart.
4. The MLA latent is projected from the layer input, not from [K;V]. Figure 1 corrected.
5. "250 GFLOPS" is now "250 GFLOPs per token" (an amount, not a rate).
6. The $5.576M cost is now scoped to the final training run.
7. Q8 "8x H100" (640 GB) could not hold 671 GB. Replaced.
8. Removed the unverifiable "6,200 words" line and "source materials" wording.
9. Added arXiv IDs / DOI to references; noted limits of an unanchored hash chain.
10. Added companion code (code/) as Appendix A; it is new, not from reimagined-fiesta.
