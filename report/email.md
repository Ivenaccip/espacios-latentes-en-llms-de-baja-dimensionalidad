**Subject:** Replicating and extending Plato's Key: results and three questions

Dear Vivien, Jerry, Morris and Chris,

I ran an independent replication of *Plato's Key*, plus one extension the article does not explore: whether a much smaller donor can act as a cheap patch that helps a larger model recover facts it stores but fails to state. The report is attached (8 pages), and the code, data and per-question results are public:
https://github.com/Ivenaccip/espacios-latentes-en-llms-de-baja-dimensionalidad

In short:

- **Your transfer result reproduces.** Across seven pairs (1.5B to 14B, four families) the rotated key transfers in 25–51% of swaps, with controls below 1%.
- **The small-donor patch does not hold.** With 1.5B and 2B donors the donor key rescues no more of the recipient's failures than matched-norm noise does. With 3B–8B donors there is an advantage in three pairs, of less than one point. A paraphrase or three in-context examples recover 6–14% of the failures, against 2–3% for the donor key.

While replicating I found three differences I could not reconcile (section 6 of the report), each with a question:

1. **Controls on dark memories.** You report that no control exceeds 1.1%. My donor key recovers 16–30%, in line with your 18%, but matched-norm noise added to the recipient's own key recovers 12–17%. How are your controls built?
2. **Swap partners.** My rotation controls scored 3–7% until I excluded partners whose answer is the default answer of their relation; after that they are below 1%. How do you choose the partner?
3. **The shared pairs.** Three of my pairs are in your Figure 2a. I obtain 36.7% for Qwen2.5-1.5B to 7B (yours 43%), 39.4% for Qwen2.5-7B to 14B (45%) and 51.2% for Llama-3.2-3B to Llama-3.1-8B (45%). You fit the rotation on training facts both models recall; in my data that leaves 498 facts for the first pair and gives 30.0%, against 36.7% when fitting on 4,000 training facts regardless of recall. How many facts does that leave in your setup, and does anything else (templates, grading) explain the differences?

I had to choose the templates, the grading rule and the controls myself, so these may well come from my setup. If you plan to release the code, I would gladly rerun everything under yours.

The third question matters most for what I would like to do next: a follow-up on your chaining and compression results, testing the question you raise in Figure 6: whether one shared space for many models, built with generalized Procrustes as in *Multi-Way Representation Alignment* (Achara et al., 2026), carries the key functionally and at low dimension. It rests entirely on the transfer pipeline, so if anything in my setup looks wrong to you, I would much rather hear it now than build on it.

For transparency: the code and the analysis were produced with the assistance of an AI coding assistant; I directed the study and ran the experiments.

Thank you for the article, and for your time.

Best regards,
Guillermo Montaño
