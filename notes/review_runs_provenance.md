# Provenance of the tgbl-review TGN/DyRep numbers
- Seeds 1, 3 and 4 for each model, 5-epoch cap, Tesla T4.
- Raw logs are in logs/ for TGN seeds 1, 3 and 4 and DyRep seed 1.
- TGN seed 3 was run twice. The first run scored 0.3702, but its log and per-query file were lost. The rerun scored 0.3898
  (logs/tgn_review_perquery_seed3.txt) and is the value used everywhere. The same seed can give different results on a GPU.
- For DyRep seeds 3 and 4 the Kaggle session ended before the logs were pushed. Their val/test MRR, time and memory
  were copied from the printed monitor output of that session.
