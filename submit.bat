@echo off
cd /d "E:\Devixo\Task-02-ML-Comparison"
echo Initializing repository...
git init
git add .
git commit -m "Submit Task 02 ML Comparison"
echo Creating repository on GitHub...
gh repo create task2-ml-comparison --public --source=. --remote=origin --push
echo Done.
pause
