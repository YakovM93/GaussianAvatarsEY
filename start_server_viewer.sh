#!/bin/bash
# Script to start the enhanced web viewer (server-side rendering)

# Parse arguments
HTTPS_FLAG=
PORT=7000
for arg in "$@"; do
    case $arg in
        --https) HTTPS_FLAG="--https" ;;
        --port=*) PORT="${arg#*=}" ;;
    esac
done

# 1. Kill any existing viewer on the port
fuser -k $PORT/tcp 2>/dev/null || true

# 2. Activate environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate /home/yakov-m/project/envs/gaussian-avatars

# 3. Change to project directory
cd ~/GaussianAvatarsEY

# 4. Check for GPU
if ! nvidia-smi > /dev/null 2>&1; then
    echo "❌ Error: GPU not found! You must run this on a GPU node."
    echo "Run: srun -p dym -A dym-lab -c 12 --gres=gpu:1 --pty bash"
    exit 1
fi

# 5. Start Server
if [ -n "$HTTPS_FLAG" ]; then
    echo "🔒 Starting HTTPS Web Viewer on Port $PORT..."
    PROTOCOL="https"
else
    echo "🚀 Starting HTTP Web Viewer on Port $PORT..."
    PROTOCOL="http"
fi
echo "Model: media/306/point_cloud.ply"
echo "Access at: $PROTOCOL://localhost:$PORT"

python web_viewer_server.py     --point-path media/306/point_cloud.ply     --port $PORT     $HTTPS_FLAG
