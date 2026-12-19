# Clinical archive transfer interruption

The first transfer completed all 36 primary T1w files. During the secondary T1ce transfer, a byte-range read ended early after 85,735,350 of 220,056,350 bytes. No partial file entered analysis. All 175 completed files were retained for checksum verification, including the 36 already scored. No T1ce scores had been generated.

Changed only HTTP transport to resume incomplete reads from the first missing byte and verify every response range. The earlier directory lock, selection, CRC and length checks, measurement code, model, grouping and decision rules are unchanged. The original entry point remains in the first registry commit. The release uses the revised transport and checks its hash separately. No change to the primary analysis.
