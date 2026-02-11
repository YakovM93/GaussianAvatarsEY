/**
 * Main application - initializes Three.js scene, loads model, and handles UI
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

class GaussianRenderer {
    constructor(scene, camera) {
        this.scene = scene;
        this.camera = camera;
        this.gaussianData = null;
        this.pointCloud = null;
        this.scaleModifier = 1.0;
        this.pointSize = 5.0;  // Increased from 2.0 to make Gaussians more visible
    }

    async loadGaussianData() {
        console.log('[GaussianRenderer] Starting to load Gaussian data from /api/gaussian_data');
        try {
            const response = await fetch('/api/gaussian_data');
            console.log(`[GaussianRenderer] Fetch response status: ${response.status}`);
            console.log(`[GaussianRenderer] Response headers:`, [...response.headers.entries()]);

            if (!response.ok) {
                throw new Error(`Failed to load Gaussian data: ${response.statusText} (${response.status})`);
            }

            console.log('[GaussianRenderer] Parsing JSON response...');
            this.gaussianData = await response.json();
            console.log(`[GaussianRenderer] ✓ Loaded ${this.gaussianData.num_points.toLocaleString()} Gaussians`);
            console.log(`[GaussianRenderer] Data keys:`, Object.keys(this.gaussianData));
            console.log(`[GaussianRenderer] Positions array length:`, this.gaussianData.positions.length);
            return this.gaussianData;
        } catch (error) {
            console.error('[GaussianRenderer] ERROR loading Gaussian data:', error);
            throw error;
        }
    }

    createGaussianShaderMaterial() {
        const vertexShader = `
            attribute vec3 scale;
            attribute vec4 rotation;
            attribute float opacity;
            attribute vec3 sh_dc;
            
            uniform float scaleModifier;
            uniform float pointSize;
            
            varying vec3 vColor;
            varying float vOpacity;
            
            vec3 sh_to_rgb(vec3 sh) {
                const float C0 = 0.28209479177387814;
                return sh * C0 + 0.5;
            }
            
            void main() {
                vColor = sh_to_rgb(sh_dc);
                vOpacity = opacity;
                
                vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
                gl_Position = projectionMatrix * mvPosition;
                
                float dist = length(mvPosition.xyz);
                gl_PointSize = (scale.x * scaleModifier * pointSize * 500.0) / dist;
            }
        `;

        const fragmentShader = `
            varying vec3 vColor;
            varying float vOpacity;
            
            void main() {
                vec2 coord = gl_PointCoord - vec2(0.5);
                float dist = length(coord);
                
                float alpha = exp(-dist * dist * 8.0) * vOpacity;
                
                if (dist > 0.5) discard;
                
                gl_FragColor = vec4(vColor, alpha);
            }
        `;

        return new THREE.ShaderMaterial({
            vertexShader,
            fragmentShader,
            uniforms: {
                scaleModifier: { value: this.scaleModifier },
                pointSize: { value: this.pointSize }
            },
            transparent: true,
            depthWrite: false,
            depthTest: true,
            blending: THREE.NormalBlending,
        });
    }

    createPointCloud() {
        if (!this.gaussianData) {
            throw new Error('Gaussian data not loaded');
        }

        const numPoints = this.gaussianData.num_points;
        const geometry = new THREE.BufferGeometry();

        const positions = new Float32Array(this.gaussianData.positions);
        const scales = new Float32Array(this.gaussianData.scales);
        const rotations = new Float32Array(this.gaussianData.rotations);
        const opacities = new Float32Array(this.gaussianData.opacities);
        const sh_dc = new Float32Array(this.gaussianData.sh_dc);

        geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        geometry.setAttribute('scale', new THREE.BufferAttribute(scales, 3));
        geometry.setAttribute('rotation', new THREE.BufferAttribute(rotations, 4));
        geometry.setAttribute('opacity', new THREE.BufferAttribute(opacities, 1));
        geometry.setAttribute('sh_dc', new THREE.BufferAttribute(sh_dc, 3));

        geometry.computeBoundingSphere();

        const material = this.createGaussianShaderMaterial();
        this.pointCloud = new THREE.Points(geometry, material);
        this.scene.add(this.pointCloud);

        console.log('Point cloud created and added to scene');

        return {
            boundingSphere: geometry.boundingSphere,
            numPoints: numPoints
        };
    }

    setScaleModifier(scale) {
        this.scaleModifier = scale;
        if (this.pointCloud && this.pointCloud.material.uniforms) {
            this.pointCloud.material.uniforms.scaleModifier.value = scale;
        }
    }

    setPointSize(size) {
        this.pointSize = size;
        if (this.pointCloud && this.pointCloud.material.uniforms) {
            this.pointCloud.material.uniforms.pointSize.value = size;
        }
    }

    dispose() {
        if (this.pointCloud) {
            this.pointCloud.geometry.dispose();
            this.pointCloud.material.dispose();
            this.scene.remove(this.pointCloud);
            this.pointCloud = null;
        }
    }

    getInfo() {
        return {
            numPoints: this.gaussianData?.num_points || 0,
            hasData: this.gaussianData !== null
        };
    }
}

class GaussianViewerApp {
    constructor() {
        this.scene = null;
        this.camera = null;
        this.renderer = null;
        this.controls = null;
        this.gaussianRenderer = null;
        this.stats = {
            fps: 0,
            lastTime: performance.now(),
            frameCount: 0
        };
        this.initialCameraPosition = null;
    }

    initScene() {
        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(0x000000);

        const canvas = document.getElementById('viewer-canvas');
        const aspect = canvas.clientWidth / canvas.clientHeight;
        this.camera = new THREE.PerspectiveCamera(50, aspect, 0.1, 1000);
        this.camera.position.set(0, 0, 3);

        this.renderer = new THREE.WebGLRenderer({
            canvas: canvas,
            antialias: true,
            alpha: false
        });
        this.renderer.setSize(canvas.clientWidth, canvas.clientHeight);
        this.renderer.setPixelRatio(window.devicePixelRatio);

        this.controls = new OrbitControls(this.camera, this.renderer.domElement);
        this.controls.enableDamping = true;
        this.controls.dampingFactor = 0.05;
        this.controls.screenSpacePanning = false;
        this.controls.minDistance = 0.5;
        this.controls.maxDistance = 100;

        const ambientLight = new THREE.AmbientLight(0xffffff, 0.5);
        this.scene.add(ambientLight);

        console.log('Scene initialized');
    }

    async loadModel() {
        const loadingOverlay = document.getElementById('loading-overlay');
        const loadingProgress = document.getElementById('loading-progress');

        try {
            loadingProgress.textContent = 'Fetching Gaussian data...';

            this.gaussianRenderer = new GaussianRenderer(this.scene, this.camera);
            await this.gaussianRenderer.loadGaussianData();

            loadingProgress.textContent = 'Creating point cloud...';

            const modelInfo = this.gaussianRenderer.createPointCloud();

            document.getElementById('gaussian-count').textContent =
                modelInfo.numPoints.toLocaleString();

            if (modelInfo.boundingSphere) {
                const radius = modelInfo.boundingSphere.radius;
                const center = modelInfo.boundingSphere.center;

                this.camera.position.set(
                    center.x,
                    center.y,
                    center.z + radius * 2.5
                );
                this.controls.target.copy(center);
                this.controls.update();

                this.initialCameraPosition = {
                    position: this.camera.position.clone(),
                    target: center.clone()
                };

                console.log(`Model bounds - Radius: ${radius.toFixed(2)}, Center:`, center);
            }

            loadingProgress.textContent = 'Ready!';

            setTimeout(() => {
                loadingOverlay.style.display = 'none';
            }, 500);

        } catch (error) {
            console.error('Error loading model:', error);
            this.showError(`Failed to load model: ${error.message}`);
        }
    }

    setupUI() {
        const scaleSlider = document.getElementById('scale-slider');
        const scaleValue = document.getElementById('scale-value');
        scaleSlider.addEventListener('input', (e) => {
            const value = parseFloat(e.target.value);
            scaleValue.textContent = value.toFixed(2);
            if (this.gaussianRenderer) {
                this.gaussianRenderer.setScaleModifier(value);
            }
        });

        const fovSlider = document.getElementById('fov-slider');
        const fovValue = document.getElementById('fov-value');
        fovSlider.addEventListener('input', (e) => {
            const value = parseInt(e.target.value);
            fovValue.textContent = `${value}°`;
            this.camera.fov = value;
            this.camera.updateProjectionMatrix();
        });

        const pointSizeSlider = document.getElementById('point-size-slider');
        const pointSizeValue = document.getElementById('point-size-value');
        pointSizeSlider.value = 5.0;  // Update default to match new initial value
        pointSizeValue.textContent = '5.0';  // Update display
        pointSizeSlider.addEventListener('input', (e) => {
            const value = parseFloat(e.target.value);
            pointSizeValue.textContent = value.toFixed(1);
            if (this.gaussianRenderer) {
                this.gaussianRenderer.setPointSize(value);
            }
        });

        document.getElementById('reset-camera-btn').addEventListener('click', () => {
            this.resetCamera();
        });

        document.getElementById('screenshot-btn').addEventListener('click', () => {
            this.takeScreenshot();
        });

        window.addEventListener('resize', () => {
            this.onWindowResize();
        });
    }

    resetCamera() {
        if (this.initialCameraPosition) {
            this.camera.position.copy(this.initialCameraPosition.position);
            this.controls.target.copy(this.initialCameraPosition.target);
            this.camera.fov = 50;
            this.camera.updateProjectionMatrix();
            this.controls.update();

            document.getElementById('fov-slider').value = 50;
            document.getElementById('fov-value').textContent = '50°';
        }
    }

    takeScreenshot() {
        this.renderer.render(this.scene, this.camera);
        const dataURL = this.renderer.domElement.toDataURL('image/png');

        const link = document.createElement('a');
        link.download = `gaussian-avatar-${Date.now()}.png`;
        link.href = dataURL;
        link.click();
    }

    onWindowResize() {
        const canvas = this.renderer.domElement;
        const width = canvas.clientWidth;
        const height = canvas.clientHeight;

        this.camera.aspect = width / height;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(width, height);
    }

    updateFPS() {
        this.stats.frameCount++;
        const currentTime = performance.now();
        const elapsed = currentTime - this.stats.lastTime;

        if (elapsed >= 1000) {
            this.stats.fps = Math.round((this.stats.frameCount * 1000) / elapsed);
            document.getElementById('fps-counter').textContent = this.stats.fps;
            this.stats.frameCount = 0;
            this.stats.lastTime = currentTime;
        }
    }

    updateCameraDisplay() {
        const pos = this.camera.position;
        const camPosText = `(${pos.x.toFixed(1)}, ${pos.y.toFixed(1)}, ${pos.z.toFixed(1)})`;
        document.getElementById('camera-pos').textContent = camPosText;
    }

    animate() {
        requestAnimationFrame(() => this.animate());

        this.controls.update();
        this.renderer.render(this.scene, this.camera);

        this.updateFPS();

        if (this.stats.frameCount % 10 === 0) {
            this.updateCameraDisplay();
        }
    }

    showError(message) {
        const errorDisplay = document.getElementById('error-display');
        const errorMessage = document.getElementById('error-message');
        const loadingOverlay = document.getElementById('loading-overlay');

        errorMessage.textContent = message;
        errorDisplay.style.display = 'block';
        loadingOverlay.style.display = 'none';
    }

    async start() {
        console.log('Starting GaussianAvatars Web Viewer...');

        try {
            this.initScene();
            this.setupUI();
            await this.loadModel();
            this.animate();

            console.log('Application started successfully');

        } catch (error) {
            console.error('Failed to start application:', error);
            this.showError(`Failed to start viewer: ${error.message}`);
        }
    }
}

// Start app when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    const app = new GaussianViewerApp();
    app.start();
});
