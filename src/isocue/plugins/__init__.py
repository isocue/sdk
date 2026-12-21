"""Agent-framework plugins (optional extras), zero disk I/O: `isocue.plugins.livekit` (`pip install "isocue[livekit]"`)
and `isocue.plugins.pipecat` (`pip install "isocue[pipecat]"`). Importing `isocue` or this package imports neither
framework; both plugins feed live frames to `isocue.voice_rcs.VoiceRCS`, which mixes them to mono and resamples
them to the model's rate with `isocue.resample.Resampler`, so every integration reads identical samples."""
