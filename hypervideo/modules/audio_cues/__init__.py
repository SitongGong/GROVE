"""Audio cues module: ASR + speaker diarization -> caption-stream injection.

For datasets that already ship aligned transcripts (EgoLife), use
``load_existing_egolife_transcript_as_audio_caps`` as a free fast path.
For datasets without transcripts (MM-Lifelong web videos), use
``AudioCueExtractor`` which runs Whisper + pyannote on the video.
"""

from .asr import WhisperASR, FasterWhisperASR, extract_audio_to_wav
from .diarization import PyAnnoteDiarization
from .audio_fact_injector import (
    AudioCueExtractor,
    merge_asr_with_diarization,
    speech_segments_to_caption_entries,
    merge_caption_streams,
    load_existing_egolife_transcript_as_audio_caps,
)

__all__ = [
    "WhisperASR",
    "FasterWhisperASR",
    "PyAnnoteDiarization",
    "AudioCueExtractor",
    "extract_audio_to_wav",
    "merge_asr_with_diarization",
    "speech_segments_to_caption_entries",
    "merge_caption_streams",
    "load_existing_egolife_transcript_as_audio_caps",
]
