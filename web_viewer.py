#!/usr/bin/env python3
"""
Web-based viewer for GaussianAvatars
Serves a web interface for viewing Gaussian Splatting models without X11
"""

import argparse
import gzip
import io
import json
import numpy as np
from pathlib import Path
from flask import Flask, render_template, send_file, jsonify, Response
from flask_cors import CORS
import sys

try:
    from plyfile import PlyData
except ImportError:
    print("Error: plyfile not installed. Install with: pip install plyfile")
    sys.exit(1)

import os
script_dir = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, 
            static_folder=os.path.join(script_dir, 'web_viewer_static'),
            template_folder=os.path.join(script_dir, 'web_viewer_templates'),
            static_url_path='/static')

# Enable CORS for development
CORS(app)

# Global configuration
config = {
    'point_path': None,
    'motion_path': None,
    'gaussian_data_cache': None,  # Cache parsed data
}

def parse_ply_to_gaussian_data(ply_path):
    """
    Parse PLY file and extract Gaussian Splatting parameters.
    Returns dict with positions, scales, rotations, opacities, and SH coefficients.
    """
    print(f"Parsing PLY file: {ply_path}")
    plydata = PlyData.read(ply_path)
    
    vertex_data = plydata.elements[0]
    num_points = len(vertex_data['x'])
    
    print(f"  Points found: {num_points:,}")
    
    # Extract positions (xyz)
    positions = np.stack([
        np.asarray(vertex_data['x']),
        np.asarray(vertex_data['y']),
        np.asarray(vertex_data['z'])
    ], axis=1).astype(np.float32)
    
    # Extract opacities
    opacities = np.asarray(vertex_data['opacity']).astype(np.float32)
    
    # Extract DC spherical harmonics (RGB base color)
    sh_dc = np.stack([
        np.asarray(vertex_data['f_dc_0']),
        np.asarray(vertex_data['f_dc_1']),
        np.asarray(vertex_data['f_dc_2'])
    ], axis=1).astype(np.float32)
    
    # Extract scales
    scale_names = [p.name for p in vertex_data.properties if p.name.startswith('scale_')]
    scale_names = sorted(scale_names, key=lambda x: int(x.split('_')[-1]))
    scales = np.stack([
        np.asarray(vertex_data[name]) for name in scale_names
    ], axis=1).astype(np.float32)
    
    # Extract rotations (quaternions)
    rot_names = [p.name for p in vertex_data.properties if p.name.startswith('rot')]
    rot_names = sorted(rot_names, key=lambda x: int(x.split('_')[-1]))
    rotations = np.stack([
        np.asarray(vertex_data[name]) for name in rot_names
    ], axis=1).astype(np.float32)
    
    # Optional: Extract higher-order SH coefficients
    sh_rest = None
    extra_f_names = [p.name for p in vertex_data.properties if p.name.startswith('f_rest_')]
    if extra_f_names:
        extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split('_')[-1]))
        sh_rest = np.stack([
            np.asarray(vertex_data[name]) for name in extra_f_names
        ], axis=1).astype(np.float32)
    
    result = {
        'num_points': num_points,
        'positions': positions.flatten().tolist(),  # Flatten for JSON
        'scales': scales.flatten().tolist(),
        'rotations': rotations.flatten().tolist(),
        'opacities': opacities.tolist(),
        'sh_dc': sh_dc.flatten().tolist(),
    }
    
    if sh_rest is not None:
        result['sh_rest'] = sh_rest.flatten().tolist()
        result['sh_rest_shape'] = sh_rest.shape
    
    print(f"  Data extracted successfully")
    return result

@app.route('/')
def index():
    """Serve the main viewer page"""
    return render_template('viewer.html', 
                         point_path=str(config['point_path']),
                         has_motion=config['motion_path'] is not None)

@app.route('/api/model')
def get_model():
    """Serve the raw PLY file"""
    if config['point_path'] and Path(config['point_path']).exists():
        return send_file(config['point_path'], 
                        mimetype='application/octet-stream',
                        as_attachment=True,
                        download_name='model.ply')
    return jsonify({'error': 'Model file not found'}), 404

@app.route('/api/gaussian_data')
def get_gaussian_data():
    """
    Parse PLY and serve Gaussian Splatting data as JSON (gzip compressed).
    This endpoint converts the PLY file into a format optimized for WebGL rendering.
    """
    try:
        if not config['point_path'] or not Path(config['point_path']).exists():
            return jsonify({'error': 'Model file not found'}), 404
        
        # Use cached data if available
        if config['gaussian_data_cache'] is None:
            config['gaussian_data_cache'] = parse_ply_to_gaussian_data(config['point_path'])
        
        # Convert to JSON and compress with gzip
        json_str = json.dumps(config['gaussian_data_cache'])
        
        # Compress
        buffer = io.BytesIO()
        with gzip.GzipFile(fileobj=buffer, mode='wb') as gz_file:
            gz_file.write(json_str.encode('utf-8'))
        
        compressed_data = buffer.getvalue()
        
        print(f"  Serving Gaussian data: {len(json_str):,} bytes (uncompressed), "
              f"{len(compressed_data):,} bytes (compressed)")
        
        # Return gzip compressed response
        response = Response(compressed_data)
        response.headers['Content-Type'] = 'application/json'
        response.headers['Content-Encoding'] = 'gzip'
        return response
        
    except Exception as e:
        print(f"Error parsing PLY: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/info')
def get_info():
    """Get model information"""
    info = {
        'point_path': str(config['point_path']) if config['point_path'] else None,
        'motion_path': str(config['motion_path']) if config['motion_path'] else None,
        'has_flame': config['motion_path'] is not None,
    }
    
    # Add Gaussian count if data is cached
    if config['gaussian_data_cache']:
        info['num_gaussians'] = config['gaussian_data_cache']['num_points']
    
    return jsonify(info)

def main():
    parser = argparse.ArgumentParser(description='Web-based viewer for GaussianAvatars')
    parser.add_argument('--point-path', type=Path, required=True,
                       help='Path to the gaussian splatting file (ply)')
    parser.add_argument('--motion-path', type=Path, default=None,
                       help='Path to the motion file (npz)')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                       help='Host to bind to (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=8080,
                       help='Port to bind to (default: 8080)')
    parser.add_argument('--debug', action='store_true',
                       help='Run in debug mode')
    
    args = parser.parse_args()
    
    # Validate paths
    if not args.point_path.exists():
        print(f"Error: Point cloud file not found: {args.point_path}")
        sys.exit(1)
    
    if args.motion_path and not args.motion_path.exists():
        print(f"Warning: Motion file not found: {args.motion_path}")
        args.motion_path = None
    
    # Set global config
    config['point_path'] = args.point_path
    config['motion_path'] = args.motion_path
    
    print(f"\n{'='*70}")
    print(f"  🎥 GaussianAvatars Web Viewer")
    print(f"{'='*70}")
    print(f"  Model: {args.point_path}")
    if args.motion_path:
        print(f"  Motion: {args.motion_path}")
    print(f"\n  🌐  Server starting on http://{args.host}:{args.port}")
    print(f"\n  📡 To access from your local machine:")
    print(f"     1. Create SSH tunnel:")
    print(f"        ssh -L {args.port}:localhost:{args.port} user@dym-lab3")
    print(f"     2. Open browser:")
    print(f"        http://localhost:{args.port}")
    print(f"{'='*70}\n")
    
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)

if __name__ == '__main__':
    main()
