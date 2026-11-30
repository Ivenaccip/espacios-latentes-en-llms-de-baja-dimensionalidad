**Subject:** Independent replication of Plato's Key, and a question about the dark-memory controls

Dear Vivien, Jerry, Morris and Chris,

I read *Plato's Key* with great interest and ran an independent replication, plus one extension the article does not explore: whether a much smaller donor can act as a cheap patch that helps a larger model recover facts it stores but fails to state. The report is attached (8 pages), and the code, data and per-question results are public:
https://github.com/Ivenaccip/espacios-latentes-en-llms-de-baja-dimensionalidad

In short:

- **Your transfer result reproduces.** Across seven pairs (1.5B to 14B, four families) the rotated key transfers in 25–51% of swaps, with controls below 1%.
- **The small-donor patch does not hold.** With 1.5B and 2B donors the donor key rescues no more of the recipient's failures than matched-norm noise does. With 3B–8B donors there is an advantage in three pairs, of less than one point. Rescue happens almost only where the donor itself knows the fact.
- **Re-asking the recipient recovers more.** A paraphrase or three in-context examples recover 6–14% of the failures, against 2–3% for the donor key.

While replicating I found differences with the article that I could not reconcile, and I would value your view on them:

1. **Controls on dark memories.** You report that no control exceeds 1.1%. On the comparable set, my donor key recovers 16–30%, in line with your 18%, but a control that adds matched-norm noise to the recipient's own key recovers 12–17%.
2. **Controls in transfer.** My rotation controls scored 3–7% until I excluded swap partners whose answer is the default answer of their relation; after that they are below 1%.
3. **The shared pair.** For Qwen2.5-1.5B to Qwen2.5-7B I obtain 36.7% transfer, against your 43%.

I do not know whether these come from my setup or from something substantive: I had to choose the templates, the grading rule and the construction of the controls myself. Sections 6 and 7 of the report list the differences and five concrete questions. The two that would help me most are how the controls of the dark-memory experiment are built, and how the swap partner is chosen. If you plan to release the code, I would gladly rerun everything under your exact setup.

There is a second reason I am asking. I would like to build a follow-up on your chaining and compression results: testing whether the pairwise maps can be replaced by one shared low-dimensional space with a single adapter per model. That work rests entirely on the transfer pipeline, so I want to be sure my baseline is faithful to yours before I start. If anything in my setup looks wrong to you (the templates, the layer selection, the way the swaps are built), I would much rather hear it now than build on it. The gap on the shared pair is the one that matters most for this.

For transparency: the code and the analysis were produced with the assistance of an AI coding assistant; I directed the study and ran the experiments.

Thank you for the article, and for your time.

Best regards,
Guillermo Montaño
