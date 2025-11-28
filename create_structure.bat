@echo off
echo Creating project structure...

mkdir model training static templates data models
mkdir static\css static\js static\images
mkdir data\raw data\processed
mkdir models\saved_models

echo Structure created successfully!
dir
pause