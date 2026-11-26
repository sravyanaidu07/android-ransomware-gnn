"""
Unit Tests for Preprocessing and API Extraction.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from preprocessing.api_extractor import APIExtractor
from config import NUM_CATEGORIES

def test_api_categorization():
    extractor = APIExtractor()

    # Test Crypto
    assert extractor.categorize_api("javax.crypto.Cipher.getInstance") == "CRYPTO"
    assert extractor.categorize_api("javax.crypto.spec.SecretKeySpec") == "CRYPTO"

    # Test File I/O
    assert extractor.categorize_api("java.io.FileOutputStream.write") == "FILE_IO"
    assert extractor.categorize_api("android.os.Environment.getExternalStorageDirectory") == "FILE_IO"

    # Test Device Admin Lock
    assert extractor.categorize_api("android.app.admin.DevicePolicyManager.lockNow") == "DEVICE_ADMIN_LOCK"

    # Test Network C2
    assert extractor.categorize_api("java.net.HttpURLConnection.connect") == "NETWORK_C2"

    # Test Benign
    assert extractor.categorize_api("android.app.Activity.onCreate") == "SYSTEM_BENIGN"
    assert extractor.categorize_api("android.view.View.setOnClickListener") == "SYSTEM_BENIGN"

def test_category_vector():
    extractor = APIExtractor()
    vec = extractor.get_category_vector("CRYPTO")
    assert len(vec) == NUM_CATEGORIES
    assert sum(vec) == 1.0

def test_ransomware_heuristic_score():
    extractor = APIExtractor()
    # Ransomware APIs: Crypto + File deletion + Locking
    ransom_apis = [
        "javax.crypto.Cipher",
        "java.io.FileOutputStream",
        "java.io.File.delete",
        "android.app.admin.DevicePolicyManager.lockNow"
    ]
    res = extractor.extract_api_risk_indicators(ransom_apis)
    assert res["ransomware_heuristic_score"] >= 0.70
    assert len(res["behavioral_indicators"]) >= 2
