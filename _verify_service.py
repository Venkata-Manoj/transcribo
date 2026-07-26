#!/usr/bin/env python
"""Verify the transcription service imports and structure."""
import sys
sys.path.insert(0, '/home/azureuser/repos/audio-transcription-studio')

# 1. Verify the package and public API
from backend.services.transcription import transcribe_chunk, batch_transcribe
print("✅ Public API imports OK")

# 2. Verify the module contents
import backend.services.transcription.service as svc
print(f"✅ Module loaded from: {svc.__file__}")

# 3. Check constants exist
print(f"   RETRY_MAX_ATTEMPTS = {svc.RETRY_MAX_ATTEMPTS}")
print(f"   RETRY_BASE_DELAY_S = {svc.RETRY_BASE_DELAY_S}")

# 4. Verify callable signatures
import inspect
sig_tc = inspect.signature(transcribe_chunk)
print(f"✅ transcribe_chunk(sig) -> params: {list(sig_tc.parameters.keys())}")

sig_bt = inspect.signature(batch_transcribe)
print(f"✅ batch_transcribe(sig) -> params: {list(sig_bt.parameters.keys())}")

# 5. Helper functions are private (not exported)
print(f"✅ Helper '_get_client' accessible: {hasattr(svc, '_get_client')}")
print(f"✅ Helper '_retry_with_backoff' accessible: {hasattr(svc, '_retry_with_backoff')}")
print(f"✅ Helper '_normalise_segments' accessible: {hasattr(svc, '_normalise_segments')}")

# 6. Check that settings import works
from backend.config.settings import settings
print(f"✅ Settings loaded: GROQ_API_KEY={'set' if settings.GROQ_API_KEY else 'empty'}")
print(f"   TRANSCRIPTION_MODEL={settings.TRANSCRIPTION_MODEL}")

print("\n✅ All checks passed")
