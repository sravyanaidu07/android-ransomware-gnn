"""
Safe File Upload Validation Utility for Android APKs.
Prevents file execution, path traversal, oversized uploads, and malformed files.
"""

import os
import re
import uuid
import hashlib
from pathlib import Path
from typing import Tuple, Dict, Any

from config import MAX_UPLOAD_SIZE_MB, ALLOWED_EXTENSIONS, SAFE_TEMP_DIR

# ZIP/APK Magic Bytes
ZIP_MAGIC_BYTES = b"PK\x03\x04"

def sanitize_filename(filename: str) -> str:
    """Strip path traversal characters and sanitize filename."""
    base_name = os.path.basename(filename)
    # Allow alphanumeric, underscore, hyphen, and dot
    clean_name = re.sub(r"[^a-zA-Z0-9_\-\.]", "_", base_name)
    return clean_name or f"sample_{uuid.uuid4().hex[:8]}.apk"

def validate_apk_file(file_path: Path, max_size_mb: int = MAX_UPLOAD_SIZE_MB) -> Tuple[bool, str]:
    """
    Validate that the file exists, has a permitted extension, adheres to size limits,
    and has valid ZIP/APK magic headers.
    """
    path_obj = Path(file_path)
    if not path_obj.exists():
        return False, f"File does not exist: {file_path}"
    
    # Check extension
    ext = path_obj.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return False, f"Invalid file extension '{ext}'. Only {ALLOWED_EXTENSIONS} allowed."
    
    # Check size
    file_size_bytes = path_obj.stat().st_size
    max_bytes = max_size_mb * 1024 * 1024
    if file_size_bytes == 0:
        return False, "File is empty (0 bytes)."
    if file_size_bytes > max_bytes:
        return False, f"File size ({file_size_bytes / (1024*1024):.2f} MB) exceeds maximum allowed limit of {max_size_mb} MB."
    
    # Check magic header
    try:
        with open(path_obj, "rb") as f:
            header = f.read(4)
            if header != ZIP_MAGIC_BYTES:
                return False, f"Invalid file header: Not a valid Android APK or ZIP archive (Magic: {header.hex()})."
    except Exception as e:
        return False, f"Error reading file header: {str(e)}"
    
    return True, "File validation passed successfully."

def compute_file_hashes(file_path: Path) -> Dict[str, str]:
    """Compute MD5, SHA1, and SHA256 hashes for forensic identification."""
    md5 = hashlib.md5()
    sha1 = hashlib.sha1()
    sha256 = hashlib.sha256()
    
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            md5.update(chunk)
            sha1.update(chunk)
            sha256.update(chunk)
            
    return {
        "md5": md5.hexdigest(),
        "sha1": sha1.hexdigest(),
        "sha256": sha256.hexdigest()
    }

def save_uploaded_apk(file_bytes: bytes, original_filename: str) -> Dict[str, Any]:
    """
    Safely persist uploaded APK into SAFE_TEMP_DIR with a collision-free UUID.
    Never executes the file.
    """
    clean_name = sanitize_filename(original_filename)
    sample_id = f"SMPL_{uuid.uuid4().hex[:12].upper()}"
    destination_path = SAFE_TEMP_DIR / f"{sample_id}_{clean_name}"
    
    with open(destination_path, "wb") as f:
        f.write(file_bytes)
        
    is_valid, message = validate_apk_file(destination_path)
    if not is_valid:
        # Clean up invalid file
        if destination_path.exists():
            destination_path.unlink()
        raise ValueError(f"Uploaded file failed safety validation: {message}")
        
    hashes = compute_file_hashes(destination_path)
    file_size_kb = destination_path.stat().st_size / 1024.0
    
    return {
        "sample_id": sample_id,
        "original_filename": original_filename,
        "sanitized_filename": clean_name,
        "saved_path": str(destination_path),
        "file_size_kb": round(file_size_kb, 2),
        "hashes": hashes,
        "status": "STORED_SAFELY"
    }
