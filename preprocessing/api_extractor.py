"""
API Categorization and Behavioral Signature Extractor for Android Apps.
Maps Android API calls to security domains, specifically ransomware and malware indicators.
"""

from typing import Dict, List, Tuple, Any
from config import API_CATEGORIES, CATEGORY_TO_IDX, NUM_CATEGORIES

class APIExtractor:
    """Extracts and classifies Android API calls into functional security categories."""

    def __init__(self):
        self.categories = API_CATEGORIES
        self.category_to_idx = CATEGORY_TO_IDX

    def categorize_api(self, api_signature: str) -> str:
        """
        Categorize an API call string by matching against predefined behavioral dictionaries.
        Returns the category name or 'SYSTEM_BENIGN' as default.
        """
        api_clean = api_signature.strip()
        for cat_name, patterns in self.categories.items():
            for pat in patterns:
                if pat.lower() in api_clean.lower():
                    return cat_name
        return "SYSTEM_BENIGN"

    def get_category_vector(self, category: str) -> List[float]:
        """Convert an API category to a one-hot feature vector."""
        vec = [0.0] * NUM_CATEGORIES
        idx = self.category_to_idx.get(category, self.category_to_idx["SYSTEM_BENIGN"])
        vec[idx] = 1.0
        return vec

    def extract_api_risk_indicators(self, api_list: List[str]) -> Dict[str, Any]:
        """
        Analyze a collection of API calls extracted from an APK to identify high-risk behavioral patterns.
        Specifically inspects for ransomware patterns:
        - Cryptographic operations
        - Bulk file I/O & deletion
        - Device locking & admin abuse
        - Network C2 communication
        - Anti-analysis evasion
        """
        category_counts = {cat: 0 for cat in self.categories.keys()}
        categorized_apis = []

        for api in api_list:
            cat = self.categorize_api(api)
            category_counts[cat] += 1
            categorized_apis.append({
                "api": api,
                "category": cat,
                "is_sensitive": cat != "SYSTEM_BENIGN"
            })

        # Calculate Ransomware Behavioral Triad:
        # 1. Crypto + 2. Storage Modification + 3. Locking/C2
        has_crypto = category_counts["CRYPTO"] > 0
        has_file_io = category_counts["FILE_IO"] > 0
        has_device_lock = category_counts["DEVICE_ADMIN_LOCK"] > 0
        has_network_c2 = category_counts["NETWORK_C2"] > 0
        has_evasion = category_counts["PROCESS_EVASION"] > 0

        # Heuristic Risk Score (0.0 to 1.0)
        risk_score = 0.0
        indicators = []

        if has_crypto and has_file_io:
            risk_score += 0.45
            indicators.append("Crypto-Ransomware Pattern: Co-occurrence of Cryptographic APIs with File System traversal/deletion.")
        if has_device_lock:
            risk_score += 0.35
            indicators.append("Locker Ransomware Pattern: Abuse of Device Administration / Overlay Window APIs to restrict UI access.")
        if has_network_c2 and has_crypto:
            risk_score += 0.15
            indicators.append("C2 Key Exchange Pattern: Network communication concurrent with Cryptographic cipher generation.")
        if has_evasion:
            risk_score += 0.10
            indicators.append("Anti-Analysis Pattern: Presence of emulator detection or dynamic code loading (DexClassLoader/exec).")

        risk_score = min(1.0, round(risk_score, 3))

        return {
            "category_counts": category_counts,
            "total_apis": len(api_list),
            "sensitive_apis_count": sum(c for k, c in category_counts.items() if k != "SYSTEM_BENIGN"),
            "ransomware_heuristic_score": risk_score,
            "behavioral_indicators": indicators,
            "categorized_apis": categorized_apis
        }
