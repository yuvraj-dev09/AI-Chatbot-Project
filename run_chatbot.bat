@echo off
cd /d "%~dp0"
python train.py
python chatbot.py
pause
