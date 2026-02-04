# MCHF-Net Architecture Diagram

## Mermaid Diagram (Vertical Flow)

```mermaid
flowchart TB
    subgraph Input["Input Triplet [B, 3, 224, 224]"]
        A["Amplitude (A)"]
        P["Phase (P)"]
        R["Reconstructed (R)"]
    end

    subgraph Backbones["Parallel Feature Extraction"]
        BA["EfficientNet-B0<br/>(Amplitude)"]
        BP["EfficientNet-B0<br/>(Phase)"]
        BR["EfficientNet-B0<br/>(Reconstructed)"]
    end

    A --> BA
    P --> BP
    R --> BR

    subgraph Features["Feature Maps"]
        FA["F_A<br/>[1280, 7, 7]"]
        FP["F_P<br/>[1280, 7, 7]"]
        FR["F_R<br/>[1280, 7, 7]"]
    end

    BA --> FA
    BP --> FP
    BR --> FR

    CONCAT["Channel Concatenation<br/>[3840, 7, 7]"]
    FA --> CONCAT
    FP --> CONCAT
    FR --> CONCAT

    subgraph Attention["Attention Modules"]
        CA["Channel Attention<br/>(SE Block)"]
        SA["Spatial Attention<br/>(7×7 Conv)"]
    end

    CONCAT --> CA
    CA --> SA

    GAP["Global Average Pooling<br/>[3840]"]
    SA --> GAP

    subgraph Heads["Output Heads"]
        CLS["Classification Head<br/>FC(3840→256→2)"]
        UNC["Uncertainty Head<br/>FC(3840→64→1)"]
        IMP["Channel Importance<br/>FC(3840→3)"]
    end

    GAP --> CLS
    GAP --> UNC
    GAP --> IMP

    subgraph Outputs["Outputs"]
        LOGITS["Class Logits<br/>[2]"]
        CONF["Confidence<br/>[0-1]"]
        WEIGHTS["Channel Weights<br/>[w_A, w_P, w_R]"]
    end

    CLS --> LOGITS
    UNC --> CONF
    IMP --> WEIGHTS

    style Input fill:#e1f5fe
    style Backbones fill:#fff3e0
    style Features fill:#f3e5f5
    style Attention fill:#e8f5e9
    style Heads fill:#fce4ec
    style Outputs fill:#f5f5f5
```

## Mermaid Diagram (Horizontal - More Compact)

```mermaid
flowchart LR
    subgraph Input["Input"]
        I["Triplet<br/>[3, 224, 224]"]
    end

    subgraph Split["Channel Split"]
        A["A"]
        P["P"]
        R["R"]
    end

    subgraph Backbone["3× EfficientNet-B0"]
        B1["Backbone A"]
        B2["Backbone P"]
        B3["Backbone R"]
    end

    subgraph Fusion["Attention Fusion"]
        C["Concat"]
        CA["Channel<br/>Attention"]
        SA["Spatial<br/>Attention"]
    end

    subgraph Output["Outputs"]
        CLS["Logits"]
        UNC["Confidence"]
    end

    I --> A & P & R
    A --> B1
    P --> B2
    R --> B3
    B1 & B2 & B3 --> C
    C --> CA --> SA --> CLS & UNC
```

## Simple Block Diagram (For Papers)

```mermaid
flowchart TB
    INPUT["Input Holographic Triplet<br/>(Amplitude, Phase, Reconstructed)"]

    subgraph EXTRACT["Multi-Channel Feature Extraction"]
        E1["EfficientNet-B0"]
        E2["EfficientNet-B0"]
        E3["EfficientNet-B0"]
    end

    FUSION["Feature Fusion<br/>+ Channel Attention<br/>+ Spatial Attention"]

    subgraph OUT["Multi-Task Heads"]
        O1["Classification"]
        O2["Uncertainty"]
        O3["Explainability"]
    end

    INPUT --> EXTRACT
    EXTRACT --> FUSION
    FUSION --> OUT

    style INPUT fill:#4fc3f7
    style EXTRACT fill:#ffb74d
    style FUSION fill:#81c784
    style OUT fill:#f48fb1
```
