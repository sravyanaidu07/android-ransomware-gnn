"""
Central Configuration for Android Ransomware Detection and Classification via GNN.
Author: Gubili Sravya (Final Year B.Tech CSE - Cyber Security)
Guide: Mr. B. Narendra
Institution: Ramachandra College of Engineering
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"

MODELS_DIR = BASE_DIR / "models"
SAVED_MODELS_DIR = MODELS_DIR / "saved_models"

REPORTS_DIR = BASE_DIR / "reports"
EVAL_RESULTS_DIR = REPORTS_DIR / "evaluation_results"
GEN_REPORTS_DIR = REPORTS_DIR / "generated_reports"

# Ensure essential directories exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, SAMPLE_DATA_DIR,
                  MODELS_DIR, SAVED_MODELS_DIR, REPORTS_DIR, EVAL_RESULTS_DIR, GEN_REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Application & Upload Security Settings
MAX_UPLOAD_SIZE_MB = 100
ALLOWED_EXTENSIONS = {".apk", ".zip"}
SAFE_TEMP_DIR = BASE_DIR / "data" / "raw" / "uploads"
SAFE_TEMP_DIR.mkdir(parents=True, exist_ok=True)

# Malware Classes
CLASSES = ["Benign", "Ransomware", "Other_Malware"]
CLASS_TO_IDX = {cls_name: i for i, cls_name in enumerate(CLASSES)}
IDX_TO_CLASS = {i: cls_name for i, cls_name in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

# API Categorization Taxonomy
# Maps high-risk Android and Java APIs to behavioral categories
API_CATEGORIES = {
    "CRYPTO": [
        "javax.crypto.Cipher",
        "javax.crypto.spec.SecretKeySpec",
        "javax.crypto.KeyGenerator",
        "java.security.MessageDigest",
        "javax.crypto.spec.IvParameterSpec",
        "java.security.SecureRandom",
        "java.security.KeyStore",
        "javax.crypto.Mac"
    ],
    "FILE_IO": [
        "java.io.FileOutputStream",
        "java.io.FileInputStream",
        "java.io.File.delete",
        "java.io.File.renameTo",
        "java.io.File.listFiles",
        "java.io.File.setReadable",
        "java.io.File.setWritable",
        "android.os.Environment.getExternalStorageDirectory",
        "android.os.Environment.getExternalStoragePublicDirectory",
        "java.nio.file.Files.walk",
        "java.io.RandomAccessFile"
    ],
    "DEVICE_ADMIN_LOCK": [
        "android.app.admin.DevicePolicyManager.lockNow",
        "android.app.admin.DevicePolicyManager.resetPassword",
        "android.app.admin.DevicePolicyManager",
        "android.view.WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY",
        "android.view.WindowManager.LayoutParams.TYPE_SYSTEM_ALERT",
        "android.view.WindowManager.LayoutParams.TYPE_SYSTEM_ERROR",
        "android.app.KeyguardManager",
        "android.app.admin.DeviceAdminReceiver"
    ],
    "NETWORK_C2": [
        "java.net.HttpURLConnection",
        "java.net.URL.openConnection",
        "java.net.Socket",
        "okhttp3.OkHttpClient",
        "android.net.ConnectivityManager",
        "java.net.URL",
        "org.apache.http.client.HttpClient"
    ],
    "PROCESS_EVASION": [
        "java.lang.Runtime.getRuntime.exec",
        "java.lang.ProcessBuilder",
        "dalvik.system.DexClassLoader",
        "dalvik.system.PathClassLoader",
        "java.lang.reflect.Method.invoke",
        "android.os.Debug.isDebuggerConnected",
        "android.os.Build.FINGERPRINT",
        "android.os.Build.MODEL"
    ],
    "TELEPHONY_SMS": [
        "android.telephony.SmsManager.sendTextMessage",
        "android.telephony.TelephonyManager.getDeviceId",
        "android.telephony.TelephonyManager.getSubscriberId",
        "android.telephony.TelephonyManager.getSimSerialNumber",
        "android.telephony.SmsMessage"
    ],
    "SYSTEM_BENIGN": [
        "android.app.Activity.onCreate",
        "android.view.View.setOnClickListener",
        "android.os.Bundle",
        "android.content.Intent",
        "android.widget.Toast.makeText",
        "android.util.Log.d",
        "android.util.Log.i",
        "android.app.Service.onStartCommand"
    ]
}

CATEGORY_LIST = list(API_CATEGORIES.keys())
CATEGORY_TO_IDX = {cat: i for i, cat in enumerate(CATEGORY_LIST)}
NUM_CATEGORIES = len(CATEGORY_LIST)

# MITRE ATT&CK Mobile Technique Mapping for Ransomware
MITRE_MAPPING = {
    "CRYPTO": {
        "technique_id": "T1486",
        "technique_name": "Data Encrypted for Impact",
        "description": "Adversary encrypts user files on internal and external storage to coerce ransom payment."
    },
    "FILE_IO": {
        "technique_id": "T1485",
        "technique_name": "Data Destruction / Modification",
        "description": "Mass traversal, overwriting, and deletion of user images, documents, and databases."
    },
    "DEVICE_ADMIN_LOCK": {
        "technique_id": "T1489",
        "technique_name": "Service Stop / Device Locking (Locker Ransomware)",
        "description": "Abuse of Device Administration APIs or persistent overlay windows to lock screen and block user input."
    },
    "NETWORK_C2": {
        "technique_id": "T1437",
        "technique_name": "Standard Application Layer Protocol (C2)",
        "description": "Communication with Command and Control server for encryption key exchange or victim registration."
    },
    "PROCESS_EVASION": {
        "technique_id": "T1407",
        "technique_name": "Sandbox & Emulator Evasion",
        "description": "Inspection of build properties, QEMU drivers, and debugger hooks to delay execution."
    },
    "TELEPHONY_SMS": {
        "technique_id": "T1412",
        "technique_name": "Capture SMS Data / Exfiltration",
        "description": "Extraction of device IMEI and SMS interception for secondary extortion or payment verification."
    }
}

# GNN Model Hyperparameters
GNN_CONFIG = {
    "num_features": NUM_CATEGORIES + 4, # Category one-hot (7) + in_degree, out_degree, centrality, is_sensitive (4)
    "hidden_dim": 64,
    "num_layers": 3,
    "pooling": "mean_max_jk", # Jumping Knowledge pooling (Lo et al. 2022)
    "dropout": 0.2,
    "learning_rate": 0.005,
    "weight_decay": 1e-4,
    "epochs": 40,
    "batch_size": 16,
    "random_seed": 42
}

# Risk Thresholds for Marketplace Triage
RISK_POLICY = {
    "APPROVE_THRESHOLD": 0.30,   # P(Malware + Ransomware) < 0.30 -> Benign / Clean
    "REVIEW_THRESHOLD": 0.65,    # 0.30 <= P < 0.65 -> Suspicious / Manual Review
    "REJECT_THRESHOLD": 0.65     # P >= 0.65 -> Critical Threat / Immediate Reject
}
