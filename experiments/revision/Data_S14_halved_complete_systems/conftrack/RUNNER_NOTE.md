# Runner note (written before any full run; smoke only, no metrics seen)

The original-score runner asserts that the ReID extractor was called at least once.
The first smoke run on halved scores (MOT17-05, 6 frames) failed that assertion: with
every score at or below 0.5, no candidate reaches ConfTrack's high-confidence stage
(detection_high_thr 0.6), so the extractor is not called. That is a property of the
condition, not a setup fault, so the assertion was replaced by recording the call count
(reid_calls, embeddings in each result file). Nothing else changed.
