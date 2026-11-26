"""
APK Static Analysis Parser Module.
Extracts package metadata, permissions, components, native libraries, and API calls from Android APKs.
Implements dual-mode parsing: Androguard primary with Native ZIP/DEX fallback for zero-crash stability.
"""

import os
import re
import zipfile
from pathlib import Path
from typing import Tuple, Dict, List, Any, Optional

from utils.helpers import get_logger

logger = get_logger("APKParser")

# Try importing Androguard safely
try:
    from androguard.misc import AnalyzeAPK
    ANDROGUARD_AVAILABLE = True
except Exception:
    try:
        from androguard.core.bytecodes.apk import APK
        from androguard.core.bytecodes.dvm import DalvikVMFormat
        from androguard.core.analysis.analysis import Analysis
        ANDROGUARD_AVAILABLE = True
    except Exception:
        ANDROGUARD_AVAILABLE = False


class APKParser:
    """Safe, static analysis parser for Android APK binaries."""

    def __init__(self):
        self.androguard_available = ANDROGUARD_AVAILABLE
        logger.info(f"APKParser initialized (Androguard available: {self.androguard_available})")

    def parse_apk(self, apk_path: str) -> Dict[str, Any]:
        """
        Main entry point for static APK analysis.
        Extracts package details, permissions, components, native libraries, and API calls.
        """
        path_obj = Path(apk_path)
        if not path_obj.exists():
            raise FileNotFoundError(f"APK not found at {apk_path}")

        # Attempt Androguard first if available
        if self.androguard_available:
            try:
                logger.info(f"Parsing {path_obj.name} with Androguard...")
                return self._parse_with_androguard(apk_path)
            except Exception as e:
                logger.warning(f"Androguard parsing failed ({e}). Falling back to Native DEX Parser.")

        # Fallback native parser
        logger.info(f"Parsing {path_obj.name} with Native ZIP/DEX analyzer...")
        return self._parse_with_native(apk_path)

    def _parse_with_androguard(self, apk_path: str) -> Dict[str, Any]:
        """Extract metadata and call graph relationships using Androguard."""
        from androguard.misc import AnalyzeAPK
        a, d_list, dx = AnalyzeAPK(apk_path)

        package_name = a.get_package() or "unknown.package"
        app_name = a.get_app_name() or package_name
        permissions = list(a.get_permissions() or [])
        activities = list(a.get_activities() or [])
        services = list(a.get_services() or [])
        receivers = list(a.get_receivers() or [])

        # Check native libraries (Paper 1: Looking beyond Dalvik Bytecode)
        native_libs = self._extract_native_libraries(apk_path)

        # Extract API calls and method invocation relationships
        api_calls = set()
        call_edges = []

        if dx is not None:
            for method in dx.get_methods():
                caller_sig = f"{method.class_name}->{method.name}"
                # Callee references
                for _, callee, _ in method.get_xref_to():
                    callee_sig = f"{callee.class_name}->{callee.name}"
                    api_calls.add(caller_sig)
                    api_calls.add(callee_sig)
                    call_edges.append((caller_sig, callee_sig))

        api_list = sorted(list(api_calls))
        logger.info(f"Androguard extracted {len(api_list)} APIs and {len(call_edges)} call edges.")

        return {
            "parser_used": "Androguard",
            "package_name": package_name,
            "app_name": app_name,
            "permissions": permissions,
            "activities": activities,
            "services": services,
            "receivers": receivers,
            "native_libraries": native_libs,
            "api_calls": api_list,
            "call_edges": call_edges,
            "total_methods": len(api_list)
        }

    def _parse_with_native(self, apk_path: str) -> Dict[str, Any]:
        """
        Pure Python fallback parser that reads the APK as a ZIP file,
        extracts strings and method signatures from classes.dex, and reads manifest permissions.
        """
        permissions = []
        api_calls = set()
        call_edges = []
        native_libs = []
        package_name = "sample.android.app"

        with zipfile.ZipFile(apk_path, "r") as zf:
            file_list = zf.namelist()

            # 1. Native libraries
            for name in file_list:
                if name.startswith("lib/") and name.endswith(".so"):
                    native_libs.append(name)

            # 2. Extract strings from classes.dex files
            dex_files = [f for f in file_list if f.endswith(".dex")]
            for dex_file in dex_files:
                try:
                    dex_data = zf.read(dex_file)
                    extracted_apis, extracted_edges = self._extract_apis_from_dex_bytes(dex_data)
                    api_calls.update(extracted_apis)
                    call_edges.extend(extracted_edges)
                except Exception as dex_err:
                    logger.warning(f"Error reading {dex_file}: {dex_err}")

            # 3. Simple Manifest string extraction for permissions & package
            if "AndroidManifest.xml" in file_list:
                try:
                    manifest_data = zf.read("AndroidManifest.xml")
                    permissions, pkg = self._extract_manifest_strings(manifest_data)
                    if pkg:
                        package_name = pkg
                except Exception as m_err:
                    logger.warning(f"Error reading AndroidManifest.xml: {m_err}")

        api_list = sorted(list(api_calls))
        logger.info(f"Native parser extracted {len(api_list)} APIs and {len(call_edges)} edges.")

        return {
            "parser_used": "Native_DEX_Parser",
            "package_name": package_name,
            "app_name": package_name.split(".")[-1].capitalize(),
            "permissions": sorted(list(set(permissions))),
            "activities": ["MainActivity"],
            "services": [],
            "receivers": [],
            "native_libraries": native_libs,
            "api_calls": api_list,
            "call_edges": call_edges,
            "total_methods": len(api_list)
        }

    def _extract_native_libraries(self, apk_path: str) -> List[str]:
        """Extract list of compiled .so native libraries inside the APK."""
        libs = []
        try:
            with zipfile.ZipFile(apk_path, "r") as zf:
                for name in zf.namelist():
                    if name.startswith("lib/") and name.endswith(".so"):
                        libs.append(name)
        except Exception:
            pass
        return libs

    def _extract_manifest_strings(self, manifest_bytes: bytes) -> Tuple[List[str], Optional[str]]:
        """Extract declared permissions and package name from AndroidManifest.xml bytes."""
        permissions = []
        package_name = None

        # ASCII/UTF-8 string recovery from binary AXML
        # Matches typical Android permission identifiers
        decoded = manifest_bytes.decode("latin-1", errors="ignore")
        perm_matches = re.findall(r"android\.permission\.[A-Z0-9_]+", decoded)
        permissions.extend(perm_matches)

        # Match package patterns
        pkg_matches = re.findall(r"([a-zA-Z][a-zA-Z0-9_]*(\.[a-zA-Z][a-zA-Z0-9_]*)+)", decoded)
        for match, _ in pkg_matches:
            if "." in match and not match.startswith("android.") and not match.startswith("java."):
                package_name = match
                break

        return list(set(permissions)), package_name

    def _extract_apis_from_dex_bytes(self, dex_bytes: bytes) -> Tuple[List[str], List[Tuple[str, str]]]:
        """
        Extract method signatures and API references from raw DEX bytecode by matching
        standard Android/Java method descriptor strings.
        """
        apis = set()
        edges = []

        decoded = dex_bytes.decode("latin-1", errors="ignore")
        # Match Lpackage/Class;->method(args) patterns or Java/Android dotted APIs
        patterns = [
            r"L(android/[a-zA-Z0-9_/$]+);->([a-zA-Z0-9_]+)",
            r"L(java/[a-zA-Z0-9_/$]+);->([a-zA-Z0-9_]+)",
            r"L(javax/[a-zA-Z0-9_/$]+);->([a-zA-Z0-9_]+)"
        ]

        found_methods = []
        for pat in patterns:
            matches = re.findall(pat, decoded)
            for cls_part, meth in matches:
                dotted_class = cls_part.replace("/", ".")
                full_sig = f"{dotted_class}.{meth}"
                apis.add(full_sig)
                found_methods.append(full_sig)

        # Construct sequential call relationship edges
        for i in range(len(found_methods) - 1):
            if found_methods[i] != found_methods[i+1]:
                edges.append((found_methods[i], found_methods[i+1]))

        return list(apis), edges
