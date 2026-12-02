# Introduction Draft

## Version 0 - Original (Physics Meets Geometry)

Underwater imaging presents unique challenges that fundamentally differ from terrestrial photography. As light travels through water, it undergoes wavelength-dependent absorption and scattering, causing the characteristic blue-green color cast, reduced contrast, and haze that plague underwater images. These effects are not merely aesthetic nuisances—they encode rich physical information about the scene geometry and illumination conditions.

Recent advances in neural radiance fields and 3D Gaussian Splatting (3DGS) have revolutionized novel view synthesis, enabling photorealistic rendering from sparse input views. However, when applied to underwater scenes, these methods face a fundamental dilemma: should they model water effects as part of the scene appearance to be faithfully reproduced, or as degradations to be removed? Existing approaches typically treat underwater effects as view-dependent appearance variations, learning to fit them implicitly without physical grounding. While this achieves reasonable reconstruction quality, it sacrifices interpretability and struggles to generalize across varying water conditions.

On the other hand, physics-based underwater image formation models offer principled descriptions of how light interacts with water. The Jaffe-McGlamery model and its variants describe image formation as a combination of direct transmission, forward scattering, and backscattering, each governed by physical parameters such as attenuation coefficients and scattering phase functions. More accurate models further incorporate the sun position and viewing geometry to capture the non-uniform nature of underwater illumination. However, these models require parameters—such as the sun zenith angle θ_Z and azimuth angle θ_A—that are difficult to estimate from single images, limiting their practical applicability.

**We observe a compelling synergy between 3D Gaussian Splatting and physics-based underwater modeling.** The camera poses that 3DGS requires for multi-view reconstruction are precisely what physical scattering models need to compute view-dependent light transport. In world coordinates, the sun position is fixed; it is only the camera rotation that determines how scattering appears from each viewpoint. This simple observation has profound implications: rather than estimating physical parameters independently for each image, we can learn them once in a global coordinate frame and let the known camera geometry handle view-dependent variations automatically.

Building on this insight, we propose **[Method Name]**, a physics-integrated 3D Gaussian Splatting framework for underwater scene reconstruction and restoration. Our key idea is to parameterize underwater image formation using physically meaningful quantities—sun angles, attenuation coefficients, and backscatter strengths—that are jointly optimized with the Gaussian scene representation. The camera rotation matrix, already available in 3DGS, transforms global illumination parameters into per-view scattering effects without requiring any additional input or preprocessing.

To handle per-image variations in water conditions and camera exposure, we introduce a lightweight appearance embedding scheme. Each training view is assigned a learnable embedding vector that modulates the physical parameters, capturing subtle differences that a single global model cannot explain. For novel view synthesis, we design a learned interpolation network that predicts embeddings for unseen viewpoints based on their spatial relationship to training cameras, ensuring smooth and physically plausible transitions.

Our contributions can be summarized as follows:

- We identify a natural synergy between 3DGS camera geometry and physics-based underwater modeling, showing that multi-view constraints enable accurate estimation of physical parameters that are intractable from single images.

- We propose a physics-integrated 3DGS framework that jointly learns scene geometry, appearance, and physical scattering parameters in an end-to-end manner, producing both high-quality novel views and restored clear-water imagery.

- We introduce a per-image appearance embedding with learned interpolation, effectively handling water condition variations while maintaining view consistency.

- Extensive experiments on real-world underwater datasets demonstrate that our method achieves state-of-the-art novel view synthesis quality while recovering physically interpretable parameters.

---

## Version 1 - Clear Logic Chain (新版，逻辑更清晰)

**[开篇：任务定义]**

Underwater 3D reconstruction is crucial for marine science, underwater archaeology, and robotic navigation. While 3D Gaussian Splatting (3DGS) has achieved remarkable success in terrestrial novel view synthesis, applying it to underwater scenes remains challenging. The core difficulty lies in the complex light transport underwater: images captured at different viewpoints exhibit varying degrees of color distortion, contrast loss, and haze—effects that standard 3DGS struggles to model correctly.

**[物理根源：为什么需要 θ]**

These visual degradations are not random noise but follow precise physical laws. Underwater image formation is governed by two key phenomena: **backscattering** (ambient light scattered toward the camera) and **attenuation** (scene radiance absorbed along the optical path). Critically, both effects depend on the **relative direction between the light source and the camera**. When the camera faces toward the sun, backscatter is maximized; when facing away, it is minimized. This directional dependence can be characterized by two angles: the sun's zenith angle θ_Z and azimuth angle θ_A relative to the camera's viewing direction.

**[精确建模的好处]**

Accurate modeling of θ_Z and θ_A enables **view-dependent scattering computation**: for each camera pose, we can predict exactly how much backscatter and attenuation should appear. This is fundamentally more principled than treating water effects as generic appearance variations to be learned implicitly. However, estimating these angles from a single image is an ill-posed problem—the same visual appearance could arise from different combinations of sun position, water properties, and scene geometry.

**[关键洞察：3DGS 的契合]**

Here we make a key observation: **3DGS already provides exactly what physics-based scattering models need.** In multi-view reconstruction, camera poses (R, t) are known for every input image. If we parameterize the sun position in the **world coordinate frame**, then the per-view sun direction is simply a rotation away:

```
sun_direction_camera = R @ sun_direction_world
```

This transforms the ill-posed single-image estimation into a well-constrained multi-view optimization: we learn θ_Z and θ_A once globally, and the camera rotation R automatically yields the correct view-dependent scattering for each image. The physics and the geometry reinforce each other.

**[方法概述]**

Building on this insight, we propose **[Method Name]**, which integrates physics-based underwater image formation directly into the 3DGS rendering pipeline. Our model jointly optimizes:
- Scene geometry (Gaussian positions, shapes, colors)
- Physical parameters (θ_Z, θ_A, attenuation coefficients, backscatter strength)
- Per-image appearance embeddings (to handle residual variations)

For novel view synthesis, we introduce a learned interpolation network that predicts appearance embeddings for unseen viewpoints, ensuring physically consistent rendering across the scene.

**[贡献]**

Our contributions are:

1. **Physics-Geometry Synergy**: We show that the camera poses in 3DGS naturally enable learning of physical scattering parameters (θ_Z, θ_A) that are intractable from single images.

2. **End-to-End Framework**: We integrate a physics-based underwater model into 3DGS, jointly learning scene geometry and physical parameters without preprocessing.

3. **Appearance Embedding with Learned Interpolation**: We handle per-image variations while maintaining view consistency through a learned interpolation network.

4. **State-of-the-Art Results**: Experiments on real underwater datasets demonstrate superior novel view synthesis quality and physically interpretable parameter recovery.

---

## Version 2 - 逻辑链图解

```
┌─────────────────────────────────────────────────────────────────┐
│  任务：水下三维重建 (Underwater 3D Reconstruction)              │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  挑战：水效应是 view-dependent 的                               │
│  - 面朝太阳：backscatter 最强                                   │
│  - 背对太阳：backscatter 最弱                                   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  物理本质：需要知道太阳相对于相机的方向 (θZ, θA)                 │
│  → 才能精确计算每个视角的散射                                    │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  单图问题：θZ, θA 估不准 (ill-posed)                            │
│  → 同样的图像可能对应不同的太阳位置                              │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  💡 关键洞察：3DGS 已有相机位姿 R！                              │
│                                                                 │
│  sun_camera = R @ sun_world                                     │
│                                                                 │
│  → 全局学一次太阳位置，R 自动处理 view-dependent                 │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  方法：Physics-integrated 3DGS                                  │
│  - 物理约束 + 几何约束 互相促进                                  │
│  - 端到端优化，无需预处理                                        │
└─────────────────────────────────────────────────────────────────┘
```

## Version 3 - 精简学术版

Underwater 3D reconstruction with 3D Gaussian Splatting (3DGS) is challenging because water-induced scattering and attenuation vary with viewing direction. Physically, these effects depend on the **sun position relative to the camera** (θ_Z, θ_A), but estimating these angles from single images is ill-posed.

We observe that 3DGS inherently provides the missing constraint: **camera poses**. By parameterizing sun position in world coordinates, the per-view scattering direction becomes a simple rotation: `sun_cam = R @ sun_world`. This transforms ill-posed single-image estimation into well-constrained multi-view optimization.

We propose **[Method Name]**, integrating physics-based scattering into 3DGS. Physical parameters are learned globally and transformed per-view via camera rotation. A learned interpolation network ensures consistent novel view synthesis. Experiments show state-of-the-art results with physically interpretable parameters.

---

## Key Sentences (可直接使用)

**Opening hook (任务导向):**
> "Underwater 3D reconstruction demands more than fitting appearances—it requires understanding the physics of light transport through water."

**Why θ matters (物理解释):**
> "Underwater scattering is inherently view-dependent: it varies with the angle between the camera and the sun. Without knowing this angle, accurate reconstruction is impossible."

**The problem (单图困境):**
> "Estimating sun direction from a single underwater image is fundamentally ill-posed—the same visual appearance can arise from countless combinations of sun position and water properties."

**Core insight (关键洞察):**
> "We observe that 3DGS already provides the missing piece: camera poses. The sun position is fixed in the world; only the camera moves. By learning θ_Z and θ_A once globally, the known camera rotation R yields the correct view-dependent scattering for every image."

**One-liner:**
> "The sun doesn't move between frames; only the camera does. 3DGS already knows where the camera points—we simply teach it where the sun is."

**Elegance pitch:**
> "Physics and geometry reinforce each other: physical constraints help reconstruct geometry, while geometric constraints help estimate physical parameters."

---

## Version 4 - Mixed (推荐)

Underwater 3D reconstruction is essential for marine science, underwater archaeology, and robotic navigation. While 3D Gaussian Splatting (3DGS) has achieved remarkable success in novel view synthesis, applying it to underwater scenes remains challenging. Images captured underwater exhibit color distortion, reduced contrast, and haze that vary significantly across viewpoints—effects that standard 3DGS struggles to model correctly.

These visual degradations are not random artifacts but follow precise physical laws. Underwater image formation is governed by two phenomena: **backscattering**, where ambient light is scattered toward the camera, and **attenuation**, where scene radiance is absorbed along the optical path. Critically, both effects depend on the **relative direction between the light source and the camera**. When the camera faces toward the sun, backscatter reaches its maximum; when facing away, it diminishes. This directional dependence is characterized by the sun's zenith angle θ_Z and azimuth angle θ_A relative to the camera.

Accurate modeling of these angles enables principled, view-dependent scattering computation—fundamentally more robust than treating water effects as generic appearance variations. However, estimating θ_Z and θ_A from a single image is ill-posed: the same visual appearance can arise from different combinations of sun position, water properties, and scene depth.

**We observe a natural synergy between 3DGS and physics-based underwater modeling.** In multi-view reconstruction, camera poses (R, t) are known for every input image. If we parameterize the sun position in world coordinates, the per-view sun direction becomes a simple rotation:

```
sun_direction_camera = R @ sun_direction_world
```

This transforms the ill-posed single-image problem into a well-constrained multi-view optimization: we learn θ_Z and θ_A once globally, and the camera rotation R automatically yields view-dependent scattering for each image. The physics and geometry reinforce each other—physical constraints improve geometric reconstruction, while geometric constraints enable accurate physical parameter estimation.

Building on this insight, we propose **[Method Name]**, a physics-integrated 3DGS framework that jointly optimizes scene geometry, physical scattering parameters, and per-image appearance embeddings. The appearance embeddings capture residual variations (e.g., exposure differences, local water conditions) that a single global model cannot explain. For novel views, we introduce a learned interpolation network that predicts embeddings based on spatial relationships to training cameras, ensuring physically consistent synthesis.

Our contributions are:

1. **Physics-Geometry Synergy**: We identify that camera poses in 3DGS naturally enable learning physical scattering parameters (θ_Z, θ_A) that are intractable from single images.

2. **End-to-End Physics Integration**: We embed a physics-based underwater model into 3DGS, jointly optimizing geometry and physical parameters without preprocessing.

3. **Learned Appearance Interpolation**: We handle per-image variations while ensuring view-consistent novel synthesis through an attention-based interpolation network.

4. **State-of-the-Art Performance**: Experiments on real underwater datasets demonstrate superior reconstruction quality with physically interpretable parameters.
