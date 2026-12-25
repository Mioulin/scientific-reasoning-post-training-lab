# Does a smaller update suffice?

This exploratory question arose after inspecting the Qwen and Tülu results. Those results showed a reduction in avoidance together with an increase in following. The main protocol and its decision rules remain unchanged.

First measure the fate of originally reversing decisions directly on matched prompts. Tabulate every transition among avoiding the field, following it, staying with one answer and having a tie. Separate stable correct choices from stable errors. Average matched counts over fits. Use the same evaluation blocks as the main analysis.

Then consider replacing a fitted head w₁ with w₀ + λ(w₁ − w₀) for 0 ≤ λ ≤ 1. Its reward difference for any two candidates is affine in λ because the features are frozen. For the 384 questions under two ID assignments, sort all zero crossings in the open unit interval. At each interval midpoint and both endpoints compute the instability and fraction fully correct. The ranking is constant between consecutive crossings. Exactly at a crossing, a tie cannot improve either criterion relative to adjacent rankings. Treat numerical margins as recorded in double precision.

For each fit report minimum instability and maximum complete accuracy separately. These are optimistic test-set envelopes. They can use different strengths, ignore all preservation requirements and even use a separate best strength for each of the nine fits. They quantify the limit of scaling these particular learned updates. They are unsuitable as held-out results of a chosen method. No new fit or choice for deployment is made.
