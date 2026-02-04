"""
Generate MCHF-Net Architecture Diagram for IEEE Paper
Run: python generate_architecture_diagram.py
Output: architecture_mchf_net.png
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

def create_architecture_diagram():
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')
    ax.set_aspect('equal')

    # Colors
    colors = {
        'input': '#e3f2fd',
        'input_border': '#1976d2',
        'amp': '#ef5350',
        'phase': '#42a5f5',
        'recon': '#66bb6a',
        'backbone': '#fff8e1',
        'backbone_border': '#f57c00',
        'concat': '#e1bee7',
        'concat_border': '#7b1fa2',
        'attention': '#e8f5e9',
        'attention_border': '#388e3c',
        'gap': '#b3e5fc',
        'gap_border': '#0288d1',
        'head': '#fce4ec',
        'head_border': '#c2185b',
        'arrow': '#555555',
        'text': '#333333'
    }

    # Helper function for rounded rectangles
    def add_box(x, y, w, h, color, border_color, text_lines, fontsize=10, text_color='black'):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                             facecolor=color, edgecolor=border_color, linewidth=2)
        ax.add_patch(box)

        # Add text
        line_height = 0.25
        start_y = y + h/2 + (len(text_lines)-1) * line_height / 2
        for i, line in enumerate(text_lines):
            weight = 'bold' if i == 0 else 'normal'
            size = fontsize if i == 0 else fontsize - 1
            ax.text(x + w/2, start_y - i*line_height, line,
                   ha='center', va='center', fontsize=size, fontweight=weight, color=text_color)

    def add_arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle='->', color=colors['arrow'], lw=1.5))

    # Title
    ax.text(7, 9.7, 'MCHF-Net: Multi-Channel Holographic Fusion Network',
            ha='center', va='center', fontsize=14, fontweight='bold', color=colors['text'])

    # ===== INPUT SECTION =====
    add_box(4.5, 8.8, 5, 0.7, colors['input'], colors['input_border'],
            ['Input Holographic Triplet', '[B, 3, 224, 224]'], fontsize=11, text_color=colors['input_border'])

    # Arrows from input to channels
    add_arrow(5.5, 8.8, 2.5, 8.2)
    add_arrow(7, 8.8, 7, 8.2)
    add_arrow(8.5, 8.8, 11.5, 8.2)

    # ===== THREE CHANNELS =====
    add_box(1, 7.5, 3, 0.65, colors['amp'], colors['amp'],
            ['Amplitude (A)', '[1, 224, 224]'], fontsize=10, text_color='white')

    add_box(5.5, 7.5, 3, 0.65, colors['phase'], colors['phase'],
            ['Phase (P)', '[1, 224, 224]'], fontsize=10, text_color='white')

    add_box(10, 7.5, 3, 0.65, colors['recon'], colors['recon'],
            ['Reconstructed (R)', '[1, 224, 224]'], fontsize=10, text_color='white')

    # Arrows to backbones
    add_arrow(2.5, 7.5, 2.5, 7.0)
    add_arrow(7, 7.5, 7, 7.0)
    add_arrow(11.5, 7.5, 11.5, 7.0)

    # ===== BACKBONES =====
    add_box(0.8, 6.1, 3.4, 0.8, colors['backbone'], colors['backbone_border'],
            ['EfficientNet-B0', '(Pretrained, in_chans=1)'], fontsize=10, text_color='#e65100')

    add_box(5.3, 6.1, 3.4, 0.8, colors['backbone'], colors['backbone_border'],
            ['EfficientNet-B0', '(Pretrained, in_chans=1)'], fontsize=10, text_color='#e65100')

    add_box(9.8, 6.1, 3.4, 0.8, colors['backbone'], colors['backbone_border'],
            ['EfficientNet-B0', '(Pretrained, in_chans=1)'], fontsize=10, text_color='#e65100')

    # Feature labels
    ax.text(2.5, 5.85, 'F_A [1280, 7, 7]', ha='center', va='center', fontsize=8, color='#666')
    ax.text(7, 5.85, 'F_P [1280, 7, 7]', ha='center', va='center', fontsize=8, color='#666')
    ax.text(11.5, 5.85, 'F_R [1280, 7, 7]', ha='center', va='center', fontsize=8, color='#666')

    # Arrows to concat
    add_arrow(2.5, 5.7, 5.5, 5.2)
    add_arrow(7, 5.7, 7, 5.2)
    add_arrow(11.5, 5.7, 8.5, 5.2)

    # ===== CONCATENATION =====
    add_box(4.5, 4.5, 5, 0.65, colors['concat'], colors['concat_border'],
            ['Feature Concatenation', '[3840, 7, 7]'], fontsize=10, text_color='#6a1b9a')

    # Arrow to attention
    add_arrow(7, 4.5, 7, 4.1)

    # ===== ATTENTION MODULE =====
    add_box(3, 3.0, 8, 1.0, colors['attention'], colors['attention_border'],
            ['Attention Modules'], fontsize=11, text_color='#2e7d32')

    # Sub-boxes for attention types
    add_box(3.3, 3.15, 3.5, 0.55, '#c8e6c9', colors['attention_border'],
            ['Channel Attention', '(Squeeze-Excitation)'], fontsize=9, text_color='#2e7d32')

    add_box(7.2, 3.15, 3.5, 0.55, '#c8e6c9', colors['attention_border'],
            ['Spatial Attention', '(7×7 Conv)'], fontsize=9, text_color='#2e7d32')

    # Arrow between attention modules
    ax.annotate('', xy=(7.1, 3.42), xytext=(6.9, 3.42),
               arrowprops=dict(arrowstyle='->', color=colors['attention_border'], lw=2))

    # Arrow to GAP
    add_arrow(7, 3.0, 7, 2.6)

    # ===== GLOBAL AVERAGE POOLING =====
    add_box(5, 2.0, 4, 0.5, colors['gap'], colors['gap_border'],
            ['Global Average Pooling → [3840]'], fontsize=10, text_color='#01579b')

    # Arrows to heads
    add_arrow(5.5, 2.0, 2.5, 1.5)
    add_arrow(7, 2.0, 7, 1.5)
    add_arrow(8.5, 2.0, 11.5, 1.5)

    # ===== OUTPUT HEADS =====
    add_box(0.8, 0.6, 3.4, 0.8, colors['head'], colors['head_border'],
            ['Classification Head', 'FC(3840→256→2)'], fontsize=9, text_color='#880e4f')

    add_box(5.3, 0.6, 3.4, 0.8, colors['head'], colors['head_border'],
            ['Uncertainty Head', 'FC(3840→64→1) + σ'], fontsize=9, text_color='#880e4f')

    add_box(9.8, 0.6, 3.4, 0.8, colors['head'], colors['head_border'],
            ['Channel Importance', 'FC(3840→3) + Softmax'], fontsize=9, text_color='#880e4f')

    # Output labels
    ax.text(2.5, 0.35, 'Logits [2]', ha='center', va='center', fontsize=9,
            fontweight='bold', color=colors['head_border'])
    ax.text(7, 0.35, 'Confidence [0-1]', ha='center', va='center', fontsize=9,
            fontweight='bold', color=colors['head_border'])
    ax.text(11.5, 0.35, '[w_A, w_P, w_R]', ha='center', va='center', fontsize=9,
            fontweight='bold', color=colors['head_border'])

    plt.tight_layout()

    # Save
    plt.savefig('architecture_mchf_net.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.savefig('architecture_mchf_net.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print("Saved: architecture_mchf_net.png and architecture_mchf_net.pdf")

    plt.show()

if __name__ == '__main__':
    create_architecture_diagram()
