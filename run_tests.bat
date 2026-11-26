@echo off
echo ======================================================================
echo Running Pytest Test Suite for Android Ransomware Detection...
echo ======================================================================

set OMP_NUM_THREADS=1
C:\Users\sravy\gnn_env\Scripts\python.exe -m pytest tests/ -v
pause
