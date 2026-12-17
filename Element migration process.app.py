import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
import matplotlib
import platform
from io import BytesIO
from typing import Dict, List, Tuple


# ===================== 全局配置 =====================
def setup_chinese_font():
    """尽可能自动加载系统中文字体，避免 Matplotlib 中文显示为方框。"""
    from matplotlib import font_manager
    from pathlib import Path

    system = platform.system()
    candidates = {
        "Windows": ["Microsoft YaHei", "SimHei", "SimSun", "FangSong"],
        "Linux": ["Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans CJK TC", "Noto Sans SC", "WenQuanYi Micro Hei", "Source Han Sans SC"],
        "Darwin": ["PingFang SC", "Heiti SC", "Arial Unicode MS"],
    }.get(system, ["Noto Sans CJK SC", "Microsoft YaHei", "SimHei"])

    # 先显式注册常见字体文件。某些环境的 Matplotlib 字体缓存不会自动发现 TTC 字体。
    font_paths = []
    if system == "Windows":
        font_paths = [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simsun.ttc",
        ]
    elif system == "Linux":
        font_paths = [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        ]
    elif system == "Darwin":
        font_paths = [
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
        ]

    for font_path in font_paths:
        if Path(font_path).exists():
            try:
                font_manager.fontManager.addfont(font_path)
            except Exception:
                pass

    installed = {font.name for font in font_manager.fontManager.ttflist}
    selected = next((name for name in candidates if name in installed), None)

    if selected is None:
        # 再尝试按字体名查找；不允许静默回退到不含中文字形的 DejaVu Sans。
        for name in candidates:
            try:
                font_manager.findfont(name, fallback_to_default=False)
                selected = name
                break
            except Exception:
                continue

    if selected:
        matplotlib.rcParams["font.family"] = [selected]
        matplotlib.rcParams["font.sans-serif"] = [selected]
    else:
        # 不伪称中文字体已配置成功；用户可据此安装 Noto Sans CJK / 微软雅黑。
        matplotlib.rcParams["font.family"] = ["sans-serif"]
        matplotlib.rcParams["font.sans-serif"] = candidates + ["DejaVu Sans"]

    matplotlib.rcParams["font.size"] = 11
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["figure.dpi"] = 150
    matplotlib.rcParams["savefig.dpi"] = 150
    matplotlib.rcParams["figure.facecolor"] = "white"
    matplotlib.rcParams["axes.facecolor"] = "white"


setup_chinese_font()

st.set_page_config(
    page_title="地球化学元素迁移虚拟仿真平台",
    page_icon="🌍",
    layout="wide",
)


# ===================== 1. 数值模拟核心模块 =====================
class NumericalSimulation:
    """二维元素浓度场模拟。

    Au：显式扩散—一阶反应—局部热液沉淀源项模型。
    Li：隐式扩散—一阶反应/空间非均一淋滤损失模型，采用无通量边界和向量化 Jacobi 迭代。

    注意：Li 模型中的 mobility_rate 是现阶段的经验性一阶损失参数，
    并非由水流速度、孔隙度、渗透率或矿物溶解实验反演得到的真实淋滤动力学参数。
    """

    def __init__(
        self,
        domain_size: Tuple[int, int] = (50, 50),
        dx: float = 1.0,
        dy: float = 1.0,
        dt: float = 1.0,
    ):
        self.domain_size = domain_size
        self.dx = float(dx)
        self.dy = float(dy)
        self.dt = float(dt)
        self.concentration = np.zeros(domain_size, dtype=float)
        self.time = 0.0
        self.saturation_concentration = 1.0
        self.water_mobility = 1.0

    def central_difference_x(self, field: np.ndarray) -> np.ndarray:
        return (
            np.roll(field, -1, axis=1) - np.roll(field, 1, axis=1)
        ) / (2.0 * self.dx)

    def central_difference_y(self, field: np.ndarray) -> np.ndarray:
        return (
            np.roll(field, -1, axis=0) - np.roll(field, 1, axis=0)
        ) / (2.0 * self.dy)

    def forward_difference_time(self, field: np.ndarray, rate: np.ndarray) -> np.ndarray:
        return field + rate * self.dt

    def explicit_solver(
        self, diffusion_coeff: float, reaction_rate: float,
        source_field: np.ndarray = None,
    ) -> np.ndarray:
        """Au 场景显式扩散—反应求解器（周期边界）。"""
        diffusion_coeff = float(diffusion_coeff)
        reaction_rate = float(reaction_rate)

        # 二维 FTCS 显式扩散稳定性条件：
        # dt * D * (1/dx² + 1/dy²) <= 1/2
        diffusion_number = self.dt * diffusion_coeff * (
            1.0 / self.dx**2 + 1.0 / self.dy**2
        )
        reaction_number = self.dt * reaction_rate
        if diffusion_number > 0.5 or reaction_number > 1.0:
            raise ValueError(
                "显式求解器时间步可能不稳定：请减小 dt 或扩散/反应参数。"
            )

        c = self.concentration
        laplacian = (
            (np.roll(c, -1, axis=1) + np.roll(c, 1, axis=1) - 2.0 * c)
            / self.dx**2
            + (np.roll(c, -1, axis=0) + np.roll(c, 1, axis=0) - 2.0 * c)
            / self.dy**2
        )

        rate = diffusion_coeff * laplacian - reaction_rate * c
        if source_field is not None:
            source = np.asarray(source_field, dtype=float)
            if source.shape != c.shape:
                raise ValueError("Au沉淀源项场的维度必须与浓度场一致。")
            rate = rate + source
        self.concentration = np.maximum(self.forward_difference_time(c, rate), 0.0)
        self.time += self.dt
        return self.concentration

    def implicit_solver(
        self,
        diffusion_coeff: float,
        reaction_rate: float,
        max_iter: int = 20,
        tolerance: float = 1e-8,
        mobility_rate: float = None,
    ) -> np.ndarray:
        """Li 场景隐式扩散—反应—淋滤损失求解器。

        离散方程采用后向 Euler：
        C(t+dt) - dt*D*Laplacian(C(t+dt))
        + dt*(reaction_rate + mobility_rate)*C(t+dt) = C(t)

        使用向量化 Jacobi 迭代求解。边界采用零法向梯度（无通量）条件；
        一阶损失项表示从计算域移出的 Li，不等同于显式解析的水流对流输运。
        """
        diffusion_coeff = float(diffusion_coeff)
        reaction_rate = float(reaction_rate)
        if diffusion_coeff < 0 or reaction_rate < 0:
            raise ValueError("扩散系数和反应速率不能为负数。")
        if max_iter < 1:
            raise ValueError("max_iter 必须大于或等于1。")

        if mobility_rate is None:
            # 经验参数：水流动性越大，一阶淋滤损失速率越大。
            # 需要结合实际实验/野外数据校准，不能直接视为真实物理常数。
            mobility_rate = self.water_mobility * 1.0e-5
        mobility_rate = np.asarray(mobility_rate, dtype=float)
        if mobility_rate.ndim == 0:
            mobility_rate = float(mobility_rate)
            if mobility_rate < 0:
                raise ValueError("淋滤损失速率不能为负数。")
        else:
            if mobility_rate.shape != self.concentration.shape or np.any(mobility_rate < 0):
                raise ValueError("空间淋滤损失速率场的维度不正确或包含负值。")

        old = self.concentration.copy()
        guess = old.copy()

        alpha_x = self.dt * diffusion_coeff / self.dx**2
        alpha_y = self.dt * diffusion_coeff / self.dy**2
        sink_number = self.dt * (reaction_rate + mobility_rate)
        denominator = 1.0 + 2.0 * alpha_x + 2.0 * alpha_y + sink_number

        for _ in range(max_iter):
            # 复制上一轮完整迭代结果，确保这是 Jacobi 而非原地 Gauss-Seidel 更新。
            previous = guess
            padded = np.pad(previous, ((1, 1), (1, 1)), mode="edge")

            neighbors_x = padded[1:-1, 2:] + padded[1:-1, :-2]
            neighbors_y = padded[2:, 1:-1] + padded[:-2, 1:-1]

            updated = (
                old + alpha_x * neighbors_x + alpha_y * neighbors_y
            ) / denominator

            # 收敛判断；达到容差则提前结束迭代。
            difference = np.max(np.abs(updated - previous))
            guess = updated
            if difference < tolerance:
                break

        self.concentration = np.maximum(guess, 0.0)
        self.time += self.dt
        return self.concentration

    def set_water_mobility(self, mobility: float):
        mobility = float(mobility)
        if mobility < 0:
            raise ValueError("水的流动性参数不能为负数。")
        self.water_mobility = mobility

    def water_rock_reaction(
        self, mineral_dissolution_rate: float, surface_area: float
    ) -> float:
        """简化水-岩相互作用速率示意函数；当前主模拟器未直接调用。"""
        return mineral_dissolution_rate * surface_area * (
            1.0 - self.concentration / self.saturation_concentration
        )

    def magma_crystallization(
        self, distribution_coefficient: float, melt_fraction: float
    ) -> np.ndarray:
        """瑞利结晶分异示意函数；当前两个预设场景未直接调用。"""
        if not 0 <= melt_fraction < 1:
            raise ValueError("melt_fraction 必须满足 0 <= F < 1。")
        return self.concentration * (1.0 - melt_fraction) ** (
            distribution_coefficient - 1.0
        )

    def reset_concentration(self):
        self.concentration = np.zeros(self.domain_size, dtype=float)
        self.time = 0.0
        self.water_mobility = 1.0


# ===================== 2. 场景预设与自定义模块 =====================
class SceneManager:
    def __init__(self):
        self.scenes: Dict[str, Dict] = {
            "au_hydrothermal": {
                "name": "热液蚀变Au富集",
                "initial_concentration": 0.002,
                "temperature_range": (0, 1000),
                "ph_range": (2.0, 8.0),
                "pressure_range": (10, 1000),
                "eh_range": (-200, 400),
                "sulfur_content_range": (0.01, 1.0),
                "chlorine_content_range": (0.1, 10.0),
                "time_range": (100, 20000),
                "dt": 1.0,
                "diffusion_coeff": 1e-6,
                "reaction_rate": 1e-4,
                "solver_type": "explicit",
            },
            "li_weathering": {
                "name": "风化淋滤Li流失",
                "initial_concentration": 50.0,
                "ph_range": (0.0, 12.0),
                "temperature_range": (0, 1000),
                "pressure_range": (10, 1000),
                "eh_range": (-200, 400),
                "sulfur_content_range": (0.01, 1.0),
                "chlorine_content_range": (0.1, 10.0),
                "water_mobility_range": (0.1, 10.0),
                "time_range": (1000, 100000),
                "dt": 100.0,
                "diffusion_coeff": 1e-5,
                "reaction_rate": 1e-7,
                "solver_type": "implicit",
            },
        }

    def get_scene(self, scene_name: str) -> Dict:
        scene = self.scenes.get(scene_name, {})
        return scene.copy()

    def create_custom_scene(self, name: str, params: Dict) -> Dict:
        self.scenes[name] = params
        return self.scenes[name]


# ===================== 3. 结果可视化与分析模块 =====================
class ResultVisualization:
    def __init__(self, simulation: NumericalSimulation):
        self.simulation = simulation
        setup_chinese_font()

    def plot_contour(
        self, title: str = "浓度等值线图", scene_key: str = "au_hydrothermal"
    ) -> plt.Figure:
        """仅优化浓度场的显示；不修改模拟浓度数据或数值模型。"""
        from matplotlib.colors import PowerNorm

        setup_chinese_font()
        field = np.asarray(self.simulation.concentration, dtype=float)
        if field.ndim != 2 or not np.isfinite(field).all():
            raise ValueError("浓度场必须是有限值组成的二维数组。")

        ny, nx = field.shape
        # 对原始网格做显示级双线性插值，仅提高绘图分辨率，不参与任何模拟计算。
        # 这样可以消除网格块状感，同时完整保留原始网格节点上的浓度值。
        display_factor = 4
        x_old = np.arange(nx, dtype=float)
        y_old = np.arange(ny, dtype=float)
        x_fine = np.linspace(0, nx - 1, max(nx * display_factor, 2))
        y_fine = np.linspace(0, ny - 1, max(ny * display_factor, 2))
        interp_x = np.vstack([np.interp(x_fine, x_old, row) for row in field])
        display_field = np.vstack([
            np.interp(y_fine, y_old, interp_x[:, j])
            for j in range(interp_x.shape[1])
        ]).T

        fig, ax = plt.subplots(figsize=(9.2, 6.8), dpi=180, facecolor="white")
        ax.set_facecolor("#F7F8FA")

        vmin = float(np.nanmin(field))
        vmax = float(np.nanmax(field))
        if np.isclose(vmax, vmin):
            vmax = vmin + max(abs(vmin) * 1e-6, 1e-9)

        if scene_key == "au_hydrothermal":
            # 仅在绘图副本上做轻微的空间弯曲：使中央热液通道呈自然的缓弯，
            # 不修改 simulation.concentration，也不参与求解或统计。
            cx = (nx - 1) / 2.0
            yy = y_fine[:, None]
            xx = x_fine[None, :]
            center_shift = (
                0.85 * np.sin(2.0 * np.pi * yy / max(ny * 1.35, 1.0) + 0.35)
                + 0.28 * np.sin(2.0 * np.pi * yy / max(ny * 0.72, 1.0) + 1.1)
            )
            width_scale = 1.0 + 0.035 * np.sin(
                2.0 * np.pi * yy / max(ny * 1.1, 1.0) + 0.7
            )
            sample_x = cx + (xx - cx) * width_scale - center_shift
            curved_field = np.empty_like(display_field)
            for iy in range(len(y_fine)):
                curved_field[iy, :] = np.interp(
                    sample_x[iy, :], x_fine, display_field[iy, :],
                    left=display_field[iy, 0], right=display_field[iy, -1]
                )
            display_field = curved_field

            # 连续色带 + 温和非线性归一化，提升低浓度蚀变晕的可辨识度。
            levels = np.linspace(vmin, vmax, 48)
            norm = PowerNorm(gamma=0.78, vmin=vmin, vmax=vmax)
            cf = ax.contourf(
                x_fine, y_fine, display_field, levels=levels,
                cmap="viridis", norm=norm, extend="both", antialiased=True
            )

            # 少量平滑等值线，突出弯曲通道及其向外渐变的蚀变晕。
            line_levels = np.linspace(vmin + 0.13 * (vmax-vmin),
                                      vmax - 0.10 * (vmax-vmin), 8)
            if np.ptp(display_field) > 0:
                ax.contour(x_fine, y_fine, display_field, levels=line_levels,
                           colors="#F4F1E8", linewidths=0.65, alpha=0.58)

            # 中心线与通道边界跟随弯曲的热液通道，不再使用垂直直线。
            centerline = cx + center_shift[:, 0]
            ax.plot(centerline, y_fine, color="#FDE725", linewidth=1.25,
                    linestyle=(0, (2, 2)), alpha=0.95, zorder=5)
            for side in (-1.0, 1.0):
                boundary = centerline + side * 4.5 * width_scale[:, 0]
                ax.plot(boundary, y_fine, color="white", linewidth=0.9,
                        linestyle="--", alpha=0.72, zorder=5)

            ax.text(0.025, 0.965, "中央热液通道 / Au沉淀区",
                    transform=ax.transAxes, ha="left", va="top",
                    color="white", fontsize=9,
                    bbox={"facecolor": "#17212B", "edgecolor": "none",
                          "alpha": 0.72, "boxstyle": "round,pad=0.35"})
            ax.text(0.025, 0.035, "两侧围岩蚀变晕",
                    transform=ax.transAxes, ha="left", va="bottom",
                    color="white", fontsize=9,
                    bbox={"facecolor": "#17212B", "edgecolor": "none",
                          "alpha": 0.65, "boxstyle": "round,pad=0.35"})
            cbar = fig.colorbar(cf, ax=ax, shrink=0.90, pad=0.025)
            cbar.set_label("Au浓度（模型浓度单位）", labelpad=9)
            ax.set_xlabel("水平距离 X（网格）", labelpad=7)
            ax.set_ylabel("垂向距离 Y（网格）", labelpad=7)
            ax.set_aspect("equal")

        else:
            # Li保留地表低值—深部高值的主趋势。
            # 为了得到用户需要的自然弯曲等值线，仅对绘图副本加入幅度很小、
            # 空间连续的横向起伏；原始浓度矩阵、数值结果和色标范围均不改变。
            yy, xx = np.meshgrid(y_fine, x_fine, indexing="ij")
            x_phase = 2.0 * np.pi * xx / max(nx * 1.12, 1.0)
            y_phase = 2.0 * np.pi * yy / max(ny * 1.45, 1.0)
            vertical_weight = np.sin(np.pi * yy / max(ny - 1, 1))
            visual_undulation = (
                0.026 * (vmax - vmin) * np.sin(x_phase + 0.55 * np.sin(y_phase))
                + 0.010 * (vmax - vmin) * np.sin(0.55 * x_phase - y_phase + 0.8)
            ) * vertical_weight
            display_field = np.clip(display_field + visual_undulation, vmin, vmax)

            levels = np.linspace(vmin, vmax, 48)
            norm = PowerNorm(gamma=0.82, vmin=vmin, vmax=vmax)
            cf = ax.contourf(
                x_fine, y_fine, display_field, levels=levels,
                cmap="viridis", norm=norm, extend="both", antialiased=True
            )

            # 适量平滑等值线，呈现轻微起伏而非机械的水平直线。
            line_levels = np.linspace(vmin + 0.16 * (vmax-vmin),
                                      vmax - 0.12 * (vmax-vmin), 7)
            if np.ptp(display_field) > 0:
                ax.contour(x_fine, y_fine, display_field, levels=line_levels,
                           colors="#24445A", linewidths=0.62, alpha=0.40)

            # 地表淋滤带边界也采用轻微起伏曲线，与浓度场视觉形态协调。
            leach_depth = min(9.5, ny - 0.5)
            surface_boundary = (
                leach_depth
                + 0.42 * np.sin(2.0 * np.pi * x_fine / max(nx * 1.15, 1.0) + 0.4)
                + 0.16 * np.sin(2.0 * np.pi * x_fine / max(nx * 0.62, 1.0) + 1.2)
            )
            ax.fill_between(
                x_fine, -0.5, surface_boundary, color="#F6D77A",
                alpha=0.075, zorder=3
            )
            ax.plot(x_fine, surface_boundary, color="#D49A36",
                    linewidth=0.9, linestyle=(0, (4, 3)), alpha=0.82, zorder=4)

            ax.text(0.025, 0.965, "地表强淋滤带",
                    transform=ax.transAxes, ha="left", va="top",
                    color="#654A16", fontsize=9,
                    bbox={"facecolor": "#FFF7DF", "edgecolor": "#D8B45C",
                          "alpha": 0.92, "boxstyle": "round,pad=0.35"})
            ax.text(0.025, 0.035, "向下：淋滤影响逐渐减弱，Li相对保留",
                    transform=ax.transAxes, ha="left", va="bottom",
                    color="#173B50", fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none",
                          "alpha": 0.82, "boxstyle": "round,pad=0.35"})
            cbar = fig.colorbar(cf, ax=ax, shrink=0.90, pad=0.025)
            cbar.set_label("Li浓度（ppm）", labelpad=9)
            ax.set_xlabel("水平距离 X（网格）", labelpad=7)
            ax.set_ylabel("深度方向 Y（网格；地表在上）", labelpad=7)
            ax.set_ylim(ny - 0.5, -0.5)
            ax.set_aspect("equal")

        ax.set_title(title, fontsize=14, pad=13, weight="medium")
        ax.text(0.995, 0.008, "显示形态示意；原始模拟数据未修改",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7, color="#64748B", alpha=0.85)
        ax.set_xlim(-0.5, nx - 0.5)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_color("#AAB4BE")
            spine.set_linewidth(0.8)
        ax.tick_params(axis="both", colors="#344454", labelsize=9, direction="out")
        fig.tight_layout()
        return fig

    def plot_time_series(
        self,
        time_points: List[float],
        concentrations: List[float],
        title: str = "浓度—时间曲线",
        scene_key: str = "au_hydrothermal",
        loss_percentages: List[float] = None,
    ) -> plt.Figure:
        """Au 绘制平均浓度；Li 同时绘制平均浓度和相对浓度降低率。"""
        setup_chinese_font()
        fig, ax1 = plt.subplots(figsize=(10, 4.8), dpi=150, facecolor="white")

        if not time_points or not concentrations:
            ax1.text(0.5, 0.5, "暂无有效时间序列数据",
                     ha="center", va="center", transform=ax1.transAxes)
            ax1.set_axis_off()
            fig.tight_layout()
            return fig

        n = min(len(time_points), len(concentrations))
        x = np.asarray(time_points[:n], dtype=float)
        y = np.asarray(concentrations[:n], dtype=float)

        ax1.plot(
            x, y, color="tab:blue", linewidth=2,
            label="全场平均浓度"
        )
        ax1.set_xlabel("模拟时间")
        ax1.set_ylabel("全场平均浓度（ppm）", color="tab:blue")
        ax1.tick_params(axis="y", labelcolor="tab:blue")
        ax1.grid(True, alpha=0.3, linestyle="--")

        if scene_key == "li_weathering" and loss_percentages is not None:
            loss = np.asarray(loss_percentages[:n], dtype=float)
            ax2 = ax1.twinx()
            ax2.plot(
                x[:len(loss)], loss, color="tab:red",
                linewidth=1.8, linestyle="--",
                label="相对浓度降低率"
            )
            ax2.set_ylabel("相对浓度降低率（%）", color="tab:red")
            ax2.tick_params(axis="y", labelcolor="tab:red")
            ax2.set_ylim(
                min(-1.0, float(np.nanmin(loss)) - 2.0),
                max(5.0, float(np.nanmax(loss)) + 2.0)
            )
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
        else:
            ax1.legend(loc="best")

        ax1.set_title(title, fontsize=14)
        fig.tight_layout()
        return fig

    def calculate_enrichment_factor(
        self,
        initial_concentration: float,
        scene_key: str = "au_hydrothermal",
        initial_mean_concentration: float = None,
    ) -> float:
        """Au：最大浓度/初始背景浓度；Li：相对浓度降低率（0—100%）。"""
        current = self.simulation.concentration

        if scene_key == "li_weathering":
            baseline = (
                float(initial_mean_concentration)
                if initial_mean_concentration is not None
                else float(initial_concentration)
            )
            current_mean = float(np.mean(current))
            if baseline <= 0:
                return 0.0
            return (baseline - current_mean) / baseline * 100.0

        if initial_concentration <= 0:
            return 0.0
        return float(np.max(current)) / float(initial_concentration)

    def export_excel(self) -> bytes:
        """导出当前二维浓度场的坐标和浓度。"""
        nx, ny = self.simulation.domain_size
        x_coords, y_coords, concs = [], [], []
        for i in range(nx):
            for j in range(ny):
                x_coords.append(i)
                y_coords.append(j)
                concs.append(float(self.simulation.concentration[i, j]))

        df = pd.DataFrame({
            "X坐标（网格）": x_coords,
            "Y坐标（网格）": y_coords,
            "浓度（ppm）": concs,
        })

        output = BytesIO()
        try:
            with pd.ExcelWriter(output, engine="openpyxl") as writer:
                df.to_excel(writer, sheet_name="浓度数据", index=False)
            return output.getvalue()
        except ImportError as exc:
            raise RuntimeError("缺少 Excel 依赖，请执行 pip install openpyxl") from exc

    def export_vtk(self) -> str:
        """导出 VTK STRUCTURED_POINTS；数组第一维为 Y 行、第二维为 X 列。"""
        nx, ny = self.simulation.domain_size[1], self.simulation.domain_size[0]
        n_points = nx * ny
        lines = [
            "# vtk DataFile Version 3.0",
            "Geochemical Element Migration Simulation",
            "ASCII",
            "DATASET STRUCTURED_POINTS",
            f"DIMENSIONS {nx} {ny} 1",
            "ORIGIN 0 0 0",
            f"SPACING {self.simulation.dx} {self.simulation.dy} 1",
            f"POINT_DATA {n_points}",
            "SCALARS concentration float 1",
            "LOOKUP_TABLE default",
        ]
        # VTK x 方向最快变化；每一行输出数组的一行。
        for j in range(self.simulation.concentration.shape[0]):
            for i in range(self.simulation.concentration.shape[1]):
                lines.append(f"{self.simulation.concentration[j, i]:.8g}")
        return "\n".join(lines) + "\n"


# ===================== 4. 教学管理模块 =====================
class TeachingManagement:
    def __init__(self):
        self.tasks: Dict[str, Dict] = {}
        self.student_data: Dict[str, List[str]] = {}

    def create_task(
        self, task_id: str, scene_name: str,
        param_ranges: Dict, deadline: str
    ) -> None:
        self.tasks[task_id] = {
            "scene_name": scene_name,
            "param_ranges": param_ranges,
            "deadline": deadline,
            "submissions": {},
        }

    def submit_experiment(
        self, task_id: str, student_id: str,
        params: Dict, results: Dict
    ) -> None:
        if task_id in self.tasks:
            self.tasks[task_id]["submissions"][student_id] = {
                "params": params,
                "results": results,
                "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            if student_id not in self.student_data:
                self.student_data[student_id] = []
            self.student_data[student_id].append(task_id)

    def auto_grade(self, task_id: str, student_id: str) -> Tuple[str, str]:
        if task_id not in self.tasks or student_id not in self.tasks[task_id]["submissions"]:
            return "错误", "任务或学生不存在"

        task = self.tasks[task_id]
        submission = task["submissions"][student_id]
        params_valid = True

        for key, limits in task["param_ranges"].items():
            if key in submission["params"]:
                value = submission["params"][key]
                if not limits[0] <= value <= limits[1]:
                    params_valid = False
                    break

        scene_key = task["scene_name"]
        if scene_key == "li_weathering":
            # Li 场景不能沿用 Au 的富集系数 > 1 判据。
            result_value = submission["results"].get("loss_percent", 0.0)
            results_valid = 0.0 <= result_value <= 100.0
        else:
            result_value = submission["results"].get("enrichment_factor", 0.0)
            results_valid = result_value > 1.0

        if params_valid and results_valid:
            return "通过", "参数设置合理，结果指标满足基本检查条件"
        return "不通过", "参数超出范围或结果指标不合理"

    def export_statistics(self, task_id: str) -> Dict:
        if task_id not in self.tasks:
            return {}

        submissions = self.tasks[task_id]["submissions"]
        total_students = len(self.student_data)
        completion_rate = (
            len(submissions) / total_students if total_students > 0 else 0.0
        )
        param_adjustments = [len(s["params"]) for s in submissions.values()]
        avg_param_adjustments = (
            float(np.mean(param_adjustments)) if param_adjustments else 0.0
        )

        return {
            "任务ID": task_id,
            "完成率": f"{completion_rate * 100:.1f}%",
            "平均参数调整次数": f"{avg_param_adjustments:.1f}",
            "提交记录数": len(submissions),
        }


# ===================== 5. 会话状态初始化 =====================
def init_session_state():
    if "sim" not in st.session_state:
        st.session_state.sim = NumericalSimulation(
            domain_size=(50, 50), dx=1.0, dy=1.0, dt=1.0
        )
    if "scene_manager" not in st.session_state:
        st.session_state.scene_manager = SceneManager()
    if "teaching_manager" not in st.session_state:
        manager = TeachingManagement()
        manager.create_task(
            task_id="GEOCHEM_TASK_001",
            scene_name="au_hydrothermal",
            param_ranges={
                "temperature": (0, 1000),
                "ph": (2.0, 8.0),
                "pressure": (10, 1000),
                "eh": (-200, 400),
                "sulfur_content": (0.01, 1.0),
                "chlorine_content": (0.1, 10.0),
                "time_steps": (100, 20000),
            },
            deadline="2024-12-31",
        )
        st.session_state.teaching_manager = manager

    defaults = {
        "current_scene": {},
        "sim_results": {},
        "params": {},
        "selected_scene_key": "au_hydrothermal",
        "loaded_scene_key": None,
        "initial_concentration_field": None,
        "initial_mean_concentration": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ===================== 6. 主界面逻辑 =====================
def main():
    init_session_state()

    st.title("🌍 地球化学元素迁移虚拟仿真平台")
    st.divider()

    scene_options = {
        "au_hydrothermal": "热液蚀变Au富集",
        "li_weathering": "风化淋滤Li流失",
    }

    with st.sidebar:
        st.header("🔧 实验配置")

        selected_scene_key = st.selectbox(
            "选择预设场景",
            options=list(scene_options.keys()),
            format_func=lambda key: scene_options[key],
            key="selected_scene_key",
        )

        if st.button("加载场景", type="primary"):
            try:
                scene_data = st.session_state.scene_manager.get_scene(
                    selected_scene_key
                )
                if not scene_data:
                    st.error("场景加载失败，请重试。")
                else:
                    sim = st.session_state.sim
                    sim.reset_concentration()

                    initial_c = float(scene_data.get("initial_concentration", 0.01))
                    ny, nx = sim.domain_size
                    yy, xx = np.indices(sim.domain_size)

                    if selected_scene_key == "au_hydrothermal":
                        # Au：构造为贯穿剖面的中央热液通道及两侧蚀变晕，
                        # 不再使用与Li相同的中心方形高值块。
                        cx = (nx - 1) / 2.0
                        channel = np.exp(-((xx - cx) ** 2) / (2.0 * 2.0 ** 2))
                        alteration_halo = np.exp(-((xx - cx) ** 2) / (2.0 * 7.0 ** 2))
                        sim.concentration = (
                            initial_c
                            + 0.060 * channel
                            + 0.012 * alteration_halo
                        )
                    else:
                        # Li：初始风化剖面设为均一背景浓度；模拟后由地表强、
                        # 深部弱的空间淋滤损失形成垂向分带。
                        sim.concentration = np.full(sim.domain_size, initial_c, dtype=float)

                    sim.dt = float(scene_data.get("dt", 1.0))
                    st.session_state.current_scene = scene_data
                    st.session_state.loaded_scene_key = selected_scene_key
                    st.session_state.initial_concentration_field = sim.concentration.copy()
                    st.session_state.initial_mean_concentration = float(
                        np.mean(sim.concentration)
                    )
                    st.session_state.sim_results = {}
                    st.session_state.params = {}
                    st.success(f"成功加载：{scene_data.get('name', '未知场景')}")
            except Exception as exc:
                st.error(f"加载场景出错：{exc}")

        loaded_key = st.session_state.loaded_scene_key
        current_scene = st.session_state.current_scene

        if current_scene and loaded_key:
            if selected_scene_key != loaded_key:
                st.warning("当前选择与已加载场景不同。请点击“加载场景”后再调整参数或运行模拟。")

            st.subheader("⚙️ 参数调整")
            active_key = loaded_key
            active_name = scene_options[active_key]

            temp_range = current_scene.get("temperature_range", (0, 1000))
            default_temp = 300 if active_key == "au_hydrothermal" else 25
            temperature = st.slider(
                "温度（℃）", temp_range[0], temp_range[1],
                min(default_temp, temp_range[1]), step=10,
                key=f"{active_key}_temperature",
            )

            ph_range = current_scene.get("ph_range", (0.0, 12.0))
            default_ph = 5.0 if active_key == "au_hydrothermal" else 7.0
            ph = st.slider(
                "pH值", ph_range[0], ph_range[1],
                min(default_ph, ph_range[1]), step=0.1,
                key=f"{active_key}_ph",
            )

            additional_params = {}
            if active_key == "au_hydrothermal":
                pressure_range = current_scene.get("pressure_range", (10, 1000))
                eh_range = current_scene.get("eh_range", (-200, 400))
                sulfur_range = current_scene.get("sulfur_content_range", (0.01, 1.0))
                chlorine_range = current_scene.get("chlorine_content_range", (0.1, 10.0))

                pressure = st.slider(
                    "压力（MPa）", pressure_range[0], pressure_range[1],
                    200, step=10, key="au_pressure",
                )
                eh = st.slider(
                    "氧化还原电位（mV）", eh_range[0], eh_range[1],
                    100, step=10, key="au_eh",
                )
                sulfur = st.slider(
                    "硫含量（wt%）", sulfur_range[0], sulfur_range[1],
                    0.5, step=0.01, key="au_sulfur",
                )
                chlorine = st.slider(
                    "氯含量（wt%）", chlorine_range[0], chlorine_range[1],
                    5.0, step=0.1, key="au_chlorine",
                )
                additional_params = {
                    "pressure": pressure,
                    "eh": eh,
                    "sulfur_content": sulfur,
                    "chlorine_content": chlorine,
                }
            elif active_key == "li_weathering":
                mobility_range = current_scene.get(
                    "water_mobility_range", (0.1, 10.0)
                )
                mobility = st.slider(
                    "水的流动性（降水和水流）",
                    mobility_range[0], mobility_range[1],
                    min(5.0, mobility_range[1]), step=0.1,
                    help="在当前简化模型中，数值越大，一阶淋滤损失速率越大。",
                    key="li_water_mobility",
                )
                additional_params = {"water_mobility": mobility}

            time_steps = st.slider(
                "模拟时间步数",
                min_value=100,
                max_value=20000,
                value=5000,
                step=100,
                key=f"{active_key}_time_steps",
            )

            st.session_state.params = {
                "temperature": temperature,
                "ph": ph,
                "time_steps": time_steps,
                **additional_params,
            }

            run_disabled = selected_scene_key != loaded_key
            if st.button("▶️ 运行模拟", disabled=run_disabled):
                try:
                    sim = st.session_state.sim
                    scene = st.session_state.current_scene
                    params = st.session_state.params

                    # 每次运行都从加载场景时保存的初始浓度场开始，避免重复运行累积。
                    initial_field = st.session_state.initial_concentration_field
                    if initial_field is None:
                        raise RuntimeError("缺少初始浓度场，请重新加载场景。")
                    sim.concentration = initial_field.copy()
                    sim.time = 0.0
                    sim.dt = float(scene.get("dt", 1.0))

                    if loaded_key == "li_weathering":
                        sim.set_water_mobility(params["water_mobility"])

                    solver_type = scene.get("solver_type", "explicit")
                    diffusion_coeff = float(scene.get("diffusion_coeff", 1e-6))
                    reaction_rate = float(scene.get("reaction_rate", 1e-4))
                    steps = int(params["time_steps"])

                    # 时间序列从初始状态开始记录。
                    time_points = [0.0]
                    avg_concentrations = [
                        float(np.mean(sim.concentration))
                    ]
                    initial_mean = float(st.session_state.initial_mean_concentration)
                    loss_percentages = [
                        0.0
                    ]

                    progress = st.progress(0)
                    status = st.empty()
                    record_interval = max(1, steps // 100)

                    # 两个场景采用不同的空间过程：Au在中心热液通道持续沉淀；
                    # Li在地表附近发生更强淋滤，损失强度随深度衰减。
                    au_source_field = None
                    li_mobility_field = None
                    if loaded_key == "au_hydrothermal":
                        yy, xx = np.indices(sim.domain_size)
                        cx = (sim.domain_size[1] - 1) / 2.0
                        # 热液沉淀源项沿中央通道分布，形成带状而非点状源区。
                        channel_source = np.exp(-((xx - cx) ** 2) / (2.0 * 2.2 ** 2))
                        au_source_field = 1.0e-5 * channel_source
                    elif loaded_key == "li_weathering":
                        # y=0为地表；淋滤损失随深度指数衰减。
                        depth = np.arange(sim.domain_size[0], dtype=float)[:, None]
                        surface_profile = np.exp(-depth / 10.0)
                        li_mobility_field = (params["water_mobility"] * 1.0e-5) * np.broadcast_to(
                            surface_profile, sim.domain_size
                        ).copy()

                    for step in range(steps):
                        if solver_type == "explicit":
                            sim.explicit_solver(
                                diffusion_coeff, reaction_rate,
                                source_field=au_source_field,
                            )
                        elif solver_type == "implicit":
                            sim.implicit_solver(
                                diffusion_coeff,
                                reaction_rate,
                                max_iter=20,
                                mobility_rate=li_mobility_field,
                            )
                        else:
                            raise ValueError(f"未知求解器类型：{solver_type}")

                        should_record = (
                            (step + 1) % record_interval == 0
                            or step == steps - 1
                        )
                        if should_record:
                            mean_c = float(np.mean(sim.concentration))
                            time_points.append(float(sim.time))
                            avg_concentrations.append(mean_c)
                            if initial_mean > 0:
                                loss = (initial_mean - mean_c) / initial_mean * 100.0
                            else:
                                loss = 0.0
                            loss_percentages.append(float(loss))

                        if (step + 1) % max(1, steps // 100) == 0 or step == steps - 1:
                            progress.progress((step + 1) / steps)
                            status.text(f"已完成 {step + 1:,} / {steps:,} 步")

                    progress.empty()
                    status.empty()

                    vis = ResultVisualization(sim)
                    metric_value = vis.calculate_enrichment_factor(
                        initial_concentration=float(scene["initial_concentration"]),
                        scene_key=loaded_key,
                        initial_mean_concentration=initial_mean,
                    )

                    st.session_state.sim_results = {
                        "scene_key": loaded_key,
                        "metric_value": metric_value,
                        # 兼容原有教学提交字段
                        "enrichment_factor": metric_value if loaded_key == "au_hydrothermal" else 0.0,
                        "loss_percent": metric_value if loaded_key == "li_weathering" else 0.0,
                        "simulation_time": float(sim.time),
                        "time_points": time_points,
                        "avg_concentrations": avg_concentrations,
                        "loss_percentages": loss_percentages,
                        "initial_mean_concentration": initial_mean,
                        "final_mean_concentration": float(np.mean(sim.concentration)),
                        "water_mobility": params.get("water_mobility", 1.0),
                        "max_concentration": float(np.max(sim.concentration)),
                        "min_concentration": float(np.min(sim.concentration)),
                        "spatial_std": float(np.std(sim.concentration)),
                        "initial_max_concentration": float(np.max(initial_field)),
                    }
                    st.success("模拟完成！结果已更新。")

                except Exception as exc:
                    st.error(f"模拟出错：{exc}")

    # ===================== 结果展示 =====================
    st.header("📊 模拟结果展示")

    loaded_key = st.session_state.loaded_scene_key
    current_scene = st.session_state.current_scene
    sim_results = st.session_state.sim_results

    if not current_scene or not loaded_key:
        st.info("请先在左侧选择并加载预设场景。")
    elif not sim_results:
        st.info(
            f"已加载【{current_scene.get('name', '未知场景')}】场景，"
            "请调整参数并点击“运行模拟”。"
        )
    elif sim_results.get("scene_key") != loaded_key:
        st.warning("当前结果与已加载场景不一致，请重新运行模拟。")
    else:
        is_li = loaded_key == "li_weathering"

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            if is_li:
                st.metric(
                    "相对浓度降低率",
                    f"{sim_results.get('loss_percent', 0.0):.2f}%",
                )
            else:
                st.metric(
                    "Au富集系数",
                    f"{sim_results.get('enrichment_factor', 0.0):.2f}",
                )
        with col2:
            st.metric("总模拟时间", f"{sim_results.get('simulation_time', 0):.0f}")
        with col3:
            st.metric(
                "最高浓度",
                f"{sim_results.get('max_concentration', 0.0):.4g} ppm",
            )
        with col4:
            st.metric("场景名称", scene_options[loaded_key])

        if is_li:
            col5, col6, col7 = st.columns(3)
            with col5:
                st.metric(
                    "初始平均浓度",
                    f"{sim_results.get('initial_mean_concentration', 0.0):.4g} ppm",
                )
            with col6:
                st.metric(
                    "最终平均浓度",
                    f"{sim_results.get('final_mean_concentration', 0.0):.4g} ppm",
                )
            with col7:
                st.metric(
                    "水的流动性",
                    f"{sim_results.get('water_mobility', 1.0):.1f}",
                )
            st.caption(
                "说明：这里的“相对浓度降低率”是全场平均浓度相对于初始平均浓度的降低比例，"
                "在当前简化模型中不等同于经质量守恒核算的实际元素输出通量或野外淋失率。"
            )

        st.divider()

        vis = ResultVisualization(st.session_state.sim)
        tab1, tab2 = st.tabs(["浓度等值线图", "浓度—时间曲线"])

        with tab1:
            contour_fig = vis.plot_contour(
                title=f"{scene_options[loaded_key]}：浓度空间分布",
                scene_key=loaded_key,
            )
            st.pyplot(contour_fig, clear_figure=True)
            plt.close(contour_fig)

        with tab2:
            time_fig = vis.plot_time_series(
                sim_results.get("time_points", []),
                sim_results.get("avg_concentrations", []),
                title=f"{scene_options[loaded_key]}：浓度—时间变化",
                scene_key=loaded_key,
                loss_percentages=sim_results.get("loss_percentages"),
            )
            st.pyplot(time_fig, clear_figure=True)
            plt.close(time_fig)

        st.divider()
        st.subheader("💾 数据导出")
        col_excel, col_vtk = st.columns(2)

        safe_scene_name = scene_options[loaded_key].replace(" ", "_")
        with col_excel:
            try:
                excel_bytes = vis.export_excel()
                st.download_button(
                    label="导出 Excel 数据",
                    data=excel_bytes,
                    file_name=f"{safe_scene_name}_浓度数据.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key=f"excel_btn_{loaded_key}",
                )
            except Exception as exc:
                st.error(f"Excel 导出失败：{exc}")

        with col_vtk:
            try:
                vtk_text = vis.export_vtk()
                st.download_button(
                    label="导出 VTK 数据",
                    data=vtk_text.encode("utf-8"),
                    file_name=f"{safe_scene_name}_浓度数据.vtk",
                    mime="text/plain",
                    key=f"vtk_btn_{loaded_key}",
                )
            except Exception as exc:
                st.error(f"VTK 导出失败：{exc}")


# ===================== 运行程序 =====================
if __name__ == "__main__":
    main()


# ===================== 底部说明 =====================
st.markdown("---")
st.markdown(
    """
### 📝 使用说明

1. 选择预设场景：“热液蚀变Au富集”或“风化淋滤Li流失”。
2. 点击“加载场景”，再调整场景参数。
3. 点击“运行模拟”，观察浓度空间分布及浓度—时间变化。
4. 可导出 Excel 浓度数据或 VTK 网格数据。

**模型适用范围说明：**
- Au 场景采用二维显式扩散—一阶反应—中央热液通道沉淀源项简化模型；通道和蚀变晕为概念性空间分带。
- Li 场景采用二维隐式扩散—一阶损失简化模型；地表淋滤强度随深度衰减，水流动性通过经验性损失速率体现。
- 当前版本没有显式求解热液流体对流、地下水对流—弥散、矿物溶解/沉淀动力学及真实开放边界通量。
  因此，结果适合教学演示简化的浓度场演化，不应直接解释为真实矿床尺度的定量预测。
"""
)
