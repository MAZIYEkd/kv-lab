export type Locale = 'en' | 'zh' | 'ja';

export interface Translation {
  nav: {
    backPrefix: string;
    repoTag: string;
    themeLight: string;
    themeDark: string;
  };
  hero: {
    title: string;
    subtitle: string;
    intro: string;
  };
  controls: {
    sectionLabel: string;
    model: string;
    gpu: string;
    tp: string;
    weightPrecision: string;
    kvPrecision: string;
    contextLength: string;
    batchSize: string;
    mfu: string;
    bwUtil: string;
    hourlyCost: string;
    cliLabel: string;
    copy: string;
    copied: string;
    noNativeFp8: string;
    gemmaNote: string;
    mlaNote: string;
    m4Note: string;
  };
  memory: {
    sectionTitle: string;
    sectionDesc: string;
    fits: string;
    oom: string;
    weights: string;
    kvCache: string;
    overhead: string;
    free: string;
    usedOfCap: string;
    kvPerTok: string;
    vsMha: string;
    replicationNote: string;
    maxBatch: string;
    maxCtx: string;
    ttft: string;
    ttftSub: string;
    tpot: string;
    throughput: string;
    costPer1m: string;
    computeBound: string;
    memoryBound: string;
  };
  roofline: {
    sectionTitle: string;
    sectionDesc: string;
    xAxis: string;
    yAxis: string;
    nominalRoof: string;
    effectiveRoof: string;
    ridgePoint: string;
    prefill: string;
    decode: string;
    hint: string;
    activeExperts: string;
    hoverLabel: string;
    ceilLabel: string;
  };
  attention: {
    sectionTitle: string;
    sectionDesc: string;
    mhaTitle: string;
    mhaSub: string;
    gqaTitle: string;
    gqaSub: string;
    mqaTitle: string;
    mqaSub: string;
    mlaTitle: string;
    mlaSub: string;
    comparisonTitle: string;
    bytesPerTok: string;
    totalKvForCtx: string;
  };
  paged: {
    sectionTitle: string;
    sectionDesc: string;
    step: string;
    addReq: string;
    play: string;
    pause: string;
    reset: string;
    contigTitle: string;
    pagedTitle: string;
    used: string;
    internalWaste: string;
    externalWaste: string;
    totalWaste: string;
    completed: string;
    rejected: string;
    peakConcurrent: string;
    freeSlot: string;
    reservedTail: string;
    externalGap: string;
    stepLabel: string;
    poolNote: string;
  };
  caveats: {
    title: string;
    items: { heading: string; body: string }[];
    formulaTitle: string;
    footerNote: string;
  };
}

export const TRANSLATIONS: Record<Locale, Translation> = {
  en: {
    nav: {
      backPrefix: '←',
      repoTag: 'kv-lab',
      themeLight: 'Light',
      themeDark: 'Dark',
    },
    hero: {
      title: 'Transformer Inference Physics & KV-Cache Lab',
      subtitle: 'First-principles memory budgets, roofline bottlenecks, and block allocation.',
      intro:
        'Memory sizes follow exactly from published model configs. Latency and cost are estimates: by default they assume 55% of peak compute and 70% of peak memory bandwidth, and real servers are slower. Change parallelism, quantization, context or batch size to see where VRAM fills up and whether decode hits the memory wall.',
    },
    controls: {
      sectionLabel: 'Configuration',
      model: 'Model',
      gpu: 'Accelerator',
      tp: 'Tensor Parallel (TP)',
      weightPrecision: 'Weight Precision',
      kvPrecision: 'KV Cache Precision',
      contextLength: 'Context Length',
      batchSize: 'Batch Size',
      mfu: 'Compute MFU',
      bwUtil: 'Memory BW Util',
      hourlyCost: 'GPU Cost ($/hr)',
      cliLabel: 'Equivalent CLI command',
      copy: 'Copy',
      copied: 'Copied',
      noNativeFp8: 'No native FP8 Tensor Cores on this GPU; FP8 weights fall back to BF16/FP16 compute.',
      gemmaNote: 'Full-attention upper bound shown. Gemma 2 alternates 4,096-token sliding-window local layers.',
      mlaNote: 'DeepSeek-V3 MoE: 671B total, 37B active. MLA caches a 576-elem latent per layer instead of full K/V heads.',
      m4Note: 'Unified memory spec. macOS defaults to ~75% GPU wired limit unless overridden with sysctl.',
    },
    memory: {
      sectionTitle: '01 · Per-GPU VRAM Budget & Latency',
      sectionDesc: 'Sharded model weights, KV cache across active sequences, runtime/activation scratch, and analytical latency.',
      fits: 'FITS IN VRAM',
      oom: 'OUT OF MEMORY',
      weights: 'Weights',
      kvCache: 'KV Cache',
      overhead: 'Runtime + Act',
      free: 'Free VRAM',
      usedOfCap: 'used per GPU',
      kvPerTok: 'KV / token (full)',
      vsMha: 'vs naive MHA',
      replicationNote: 'replicated per TP group',
      maxBatch: 'Max batch at ctx',
      maxCtx: 'Max ctx at batch',
      ttft: 'TTFT (batched prefill)',
      ttftSub: 'Full batch prompt processing',
      tpot: 'TPOT (decode step)',
      throughput: 'Throughput',
      costPer1m: 'Est. $/1M output tok',
      computeBound: 'COMPUTE-BOUND',
      memoryBound: 'MEMORY-BOUND',
    },
    roofline: {
      sectionTitle: '02 · Log-Log Roofline Model',
      sectionDesc:
        'Arithmetic intensity (FLOPs per byte moved from HBM) determines whether a phase is capped by memory bandwidth or Tensor Core throughput. Drag Batch Size rightward to watch Decode climb toward the ridge point.',
      xAxis: 'Arithmetic Intensity (FLOP / byte)',
      yAxis: 'Achievable Throughput (TFLOPS)',
      nominalRoof: 'Datasheet peak',
      effectiveRoof: 'Effective roof (MFU / BW util)',
      ridgePoint: 'Eff. ridge',
      prefill: 'Prefill',
      decode: 'Decode',
      hint: 'Hover anywhere on the plot to inspect exact bandwidth and compute ceilings.',
      activeExperts: 'Active MoE weight read',
      hoverLabel: 'AI',
      ceilLabel: 'Roof',
    },
    attention: {
      sectionTitle: '03 · Attention KV Sharing Architectures',
      sectionDesc:
        'At long contexts, the KV cache often dominates memory bandwidth during decode. Sharing K/V heads across query groups—or compressing K/V into a low-rank latent vector (MLA)—cuts bytes per token dramatically.',
      mhaTitle: 'MHA',
      mhaSub: '1 KV head per Q head',
      gqaTitle: 'GQA',
      gqaSub: '1 KV head per group of Q',
      mqaTitle: 'MQA',
      mqaSub: '1 shared KV head for all Q',
      mlaTitle: 'MLA',
      mlaSub: 'Compressed latent + RoPE key',
      comparisonTitle: 'KV footprint across architectures (current precision & context)',
      bytesPerTok: 'Per token',
      totalKvForCtx: 'Total KV at batch × ctx',
    },
    paged: {
      sectionTitle: '04 · PagedAttention vs Contiguous KV Allocation',
      sectionDesc:
        'Pre-allocating contiguous max-length slabs traps unused tail memory inside requests and splits free space into unusable gaps. Paged blocks (16 tokens each) grow on demand and eliminate external fragmentation completely.',
      step: 'Step',
      addReq: 'Add Request',
      play: 'Auto-Play',
      pause: 'Pause',
      reset: 'Reset',
      contigTitle: 'Contiguous Reservation (max_len upfront)',
      pagedTitle: 'Paged Block Pool (16-token blocks)',
      used: 'Used tokens',
      internalWaste: 'Internal waste',
      externalWaste: 'External waste',
      totalWaste: 'Pool wasted',
      completed: 'Completed',
      rejected: 'Rejected',
      peakConcurrent: 'Peak concurrent',
      freeSlot: 'Free',
      reservedTail: 'Reserved unused tail',
      externalGap: 'External gap',
      stepLabel: 'Tick',
      poolNote: 'Shared deterministic pool: 512 tokens (32 physical blocks of 16 tokens), identical request stream.',
    },
    caveats: {
      title: 'Assumptions and limits',
      formulaTitle: 'Core Equations',
      items: [
        {
          heading: 'Dense Tensor Core peaks only',
          body: 'GPU specs exclude the 2:4 structured sparsity numbers. Compared with NVIDIA’s published TensorRT-LLM results on H100, the estimated time per output token is 14.5% too short at 2 requests/s (median of 6 settings) and 30.5% too short over all 36 published settings.',
        },
        {
          heading: 'No kernel launch or communication latency',
          body: 'The analytical roofline ignores Python dispatch overhead, NCCL all-reduce latency across TP ranks (significant on PCIe-only cards like L40S/L4/4090), and KV-cache page-table lookup cost.',
        },
        {
          heading: 'Approximated runtime & activation scratch',
          body: 'Overhead uses a 1 GiB CUDA context floor plus a capped chunked-prefill activation buffer (2,048-token window). Actual vLLM/SGLang memory plans depend on cudagraph capture count and block size.',
        },
        {
          heading: 'MoE routing & sliding-window nuance',
          body: 'DeepSeek-V3 decode weight bytes estimate unique routed experts via 1 - (1 - K/E)^B under uniform routing; real skewed routing reads fewer experts but adds load imbalance. Gemma 2 shows a full-attention upper bound.',
        },
        {
          heading: 'Features intentionally not modeled',
          body: 'Speculative decoding, prefix caching, disaggregated prefill/decode pools, and FlashAttention tiling IO are outside this single-pass analytical model.',
        },
      ],
      footerNote: 'Independent analytical tool by MA ZIYE. Specs come from public model configs and hardware datasheets; hourly prices are examples to replace with your own.',
    },
  },
  zh: {
    nav: {
      backPrefix: '←',
      repoTag: 'kv-lab',
      themeLight: '浅色',
      themeDark: '深色',
    },
    hero: {
      title: 'Transformer 推理物理与 KV-Cache 实验室',
      subtitle: '基于第一性原理的显存预算、Roofline 瓶颈分析与块分配模拟。',
      intro:
        '显存大小由公开的模型配置精确算出。延迟和成本是估算值：默认假设能用到 55% 的峰值算力和 70% 的峰值显存带宽，真实服务会更慢。调整并行度、量化精度、上下文长度或 Batch Size，可以看到显存在哪里用满，以及 Decode 何时受限于显存带宽。',
    },
    controls: {
      sectionLabel: '配置参数',
      model: '模型架构',
      gpu: '加速卡',
      tp: '张量并行 (TP)',
      weightPrecision: '权重精度',
      kvPrecision: 'KV Cache 精度',
      contextLength: '上下文长度',
      batchSize: 'Batch Size',
      mfu: '算力利用率 MFU',
      bwUtil: '显存带宽利用率',
      hourlyCost: '单卡时薪 ($/hr)',
      cliLabel: '等价 CLI 命令',
      copy: '复制',
      copied: '已复制',
      noNativeFp8: '该卡无原生 FP8 Tensor Core，FP8 权重推理会回退到 BF16/FP16 算力。',
      gemmaNote: '此处按全注意力给出显存上界；Gemma 2 实际交替使用 4,096 token 滑动窗口局部层。',
      mlaNote: 'DeepSeek-V3 MoE：总参 671B，激活 37B。MLA 每层仅缓存 576 维潜向量与解耦 RoPE Key。',
      m4Note: '统一内存规格。macOS 默认限制 GPU 可用 wired 内存约占总量 75%。',
    },
    memory: {
      sectionTitle: '01 · 单卡显存预算与延迟估算',
      sectionDesc: '切分后的模型权重、并发序列 KV Cache、运行时/激活缓冲区与 Roofline 推导延迟。',
      fits: '显存充足',
      oom: '显存溢出 (OOM)',
      weights: '模型权重',
      kvCache: 'KV Cache',
      overhead: '运行时 + 激活',
      free: '剩余显存',
      usedOfCap: '单卡已用',
      kvPerTok: '每 token KV (全模型)',
      vsMha: '相比朴素 MHA',
      replicationNote: '倍冗余（按 TP 组复制）',
      maxBatch: '当前 ctx 最大 batch',
      maxCtx: '当前 batch 最大 ctx',
      ttft: 'TTFT (整批预填充)',
      ttftSub: '整批 Prompt Prefill 耗时',
      tpot: 'TPOT (单步解码)',
      throughput: '总吞吐',
      costPer1m: '估算 $/1M 输出 tok',
      computeBound: '算力瓶颈',
      memoryBound: '带宽瓶颈',
    },
    roofline: {
      sectionTitle: '02 · 双对数 Roofline 模型',
      sectionDesc:
        '算术强度（每搬运 1 字节执行多少次 FLOP）决定当前阶段受限于显存带宽还是算力上限。向右拖动 Batch Size，观察 Decode 点如何沿着斜坡向拐点攀升。',
      xAxis: '算术强度 (FLOP / byte)',
      yAxis: '可达吞吐 (TFLOPS)',
      nominalRoof: '手册理论峰值',
      effectiveRoof: '有效上限 (MFU / 带宽利用率)',
      ridgePoint: '有效拐点',
      prefill: 'Prefill',
      decode: 'Decode',
      hint: '悬停在图上任意位置，查看该算术强度下的理论与有效吞吐上限。',
      activeExperts: 'MoE 预计读取权重占比',
      hoverLabel: 'AI',
      ceilLabel: '上限',
    },
    attention: {
      sectionTitle: '03 · 注意力 KV 共享机制对比',
      sectionDesc:
        '长上下文下 KV Cache 往往成为 Decode 阶段的带宽主导项。让多个 Q 头共享同一组 K/V 头，或通过 MLA 压缩为低秩潜向量，可以大幅降低每 token 字节数。',
      mhaTitle: 'MHA',
      mhaSub: '每个 Q 头独立拥有 K/V',
      gqaTitle: 'GQA',
      gqaSub: '每组 Q 头共享 1 组 K/V',
      mqaTitle: 'MQA',
      mqaSub: '所有 Q 头共享 1 组 K/V',
      mlaTitle: 'MLA',
      mlaSub: '低秩潜向量 + RoPE Key',
      comparisonTitle: '各架构 KV 占用对比（当前精度与上下文）',
      bytesPerTok: '每 token',
      totalKvForCtx: 'batch × ctx 总 KV',
    },
    paged: {
      sectionTitle: '04 · PagedAttention 与连续内存分配对比',
      sectionDesc:
        '预留连续最大长度切片会在请求内部锁死大量未使用的尾部空间，并把空闲区割裂成无法复用的碎片。16-token 分页块按需增长，从构造上彻底消除外部碎片。',
      step: '单步推进',
      addReq: '添加请求',
      play: '自动播放',
      pause: '暂停',
      reset: '重置',
      contigTitle: '连续预留分配（按 max_len 一次性预留）',
      pagedTitle: '分页块池（每块 16 token）',
      used: '实际使用',
      internalWaste: '内部碎片',
      externalWaste: '外部碎片',
      totalWaste: '总浪费占比',
      completed: '已完成请求',
      rejected: '被拒绝请求',
      peakConcurrent: '并发峰值',
      freeSlot: '空闲',
      reservedTail: '预留未用尾部',
      externalGap: '外部空洞',
      stepLabel: '时钟步',
      poolNote: '公平确定性对比：总容量 512 token（32 个 16-token 物理块），完全相同的请求序列。',
    },
    caveats: {
      title: '模型假设与局限',
      formulaTitle: '核心公式',
      items: [
        {
          heading: '仅使用稠密 Tensor Core 峰值',
          body: 'GPU 参数不含 2:4 稀疏峰值。与 NVIDIA 公布的 H100 TensorRT-LLM 实测相比，每个输出 token 的估算时间在每秒 2 个请求时偏短 14.5%（6 组设置的中位数），全部 36 组设置偏短 30.5%。',
        },
        {
          heading: '未计入 Kernel 启动与通信延迟',
          body: '解析 Roofline 忽略了调度开销、TP 卡间 NCCL All-Reduce 延迟（在 L40S/L4/4090 等 PCIe 卡上尤其明显）以及页表查找开销。',
        },
        {
          heading: '近似运行时与激活显存',
          body: '开销项采用 1 GiB CUDA 上下文基线加分块 Prefill（2,048 token 窗口）激活估计。真实 vLLM/SGLang 占用取决于 CUDA Graph 数量与块大小。',
        },
        {
          heading: 'MoE 路由与滑动窗口说明',
          body: 'DeepSeek-V3 Decode 权重读取量按均匀路由 1 - (1 - K/E)^B 估算被触达专家；真实偏斜路由读取专家更少但存在负载不均。Gemma 2 为全注意力上界。',
        },
        {
          heading: '未建模的高级特性',
          body: '投机解码、Prefix Cache 复用、PD 分离调度以及 FlashAttention 分块 IO 均不在此单步解析模型范围内。',
        },
      ],
      footerNote: 'MA ZIYE 的独立分析工具。参数来自公开模型配置与硬件数据手册；每小时价格只是示例，请换成你自己的价格。',
    },
  },
  ja: {
    nav: {
      backPrefix: '←',
      repoTag: 'kv-lab',
      themeLight: 'ライト',
      themeDark: 'ダーク',
    },
    hero: {
      title: 'Transformer 推論物理・KV キャッシュ研究室',
      subtitle: '第一原理に基づく VRAM 予算、Roofline ボトルネック分析、ブロック割り当てシミュレーション。',
      intro:
        'メモリ量は公開されているモデル構成から正確に計算しています。レイテンシとコストは推定値で、初期設定ではピーク演算性能の 55%、ピークメモリ帯域の 70% を使えると仮定しており、実際のサーバーはこれより遅くなります。並列数・量子化・コンテキスト長・バッチサイズを変えると、VRAM の境界とデコード時の帯域律速を確認できます。',
    },
    controls: {
      sectionLabel: '構成パラメータ',
      model: 'モデル',
      gpu: 'アクセラレータ',
      tp: 'テンソル並列 (TP)',
      weightPrecision: '重み精度',
      kvPrecision: 'KV キャッシュ精度',
      contextLength: 'コンテキスト長',
      batchSize: 'バッチサイズ',
      mfu: '演算効率 MFU',
      bwUtil: '帯域利用率',
      hourlyCost: 'GPU 単価 ($/hr)',
      cliLabel: '対応 CLI コマンド',
      copy: 'コピー',
      copied: 'コピー済',
      noNativeFp8: 'この GPU はネイティブ FP8 Tensor Core 非対応のため、FP8 重みは BF16/FP16 演算にフォールバックします。',
      gemmaNote: 'フルアテンションの上界値です。Gemma 2 は 4,096 トークンのスライディングウィンドウ層を交互に使用します。',
      mlaNote: 'DeepSeek-V3 MoE：総 671B、活性 37B。MLA は各層で 576 要素の潜在表現と分離 RoPE Key をキャッシュします。',
      m4Note: 'ユニファイドメモリ仕様。macOS の既定 GPU wired 上限は総メモリの約 75% です。',
    },
    memory: {
      sectionTitle: '01 · GPU あたり VRAM 予算とレイテンシ',
      sectionDesc: '分割済みモデル重み、並行リクエストの KV キャッシュ、ランタイム/活性値バッファ、解析レイテンシ。',
      fits: 'VRAM 収容可',
      oom: 'メモリ不足 (OOM)',
      weights: 'モデル重み',
      kvCache: 'KV キャッシュ',
      overhead: 'ランタイム + 活性',
      free: '空き VRAM',
      usedOfCap: 'GPU あたり使用',
      kvPerTok: 'KV / token (全体)',
      vsMha: '素朴な MHA 比',
      replicationNote: '倍複製（TP グループ内）',
      maxBatch: '現 ctx 最大 batch',
      maxCtx: '現 batch 最大 ctx',
      ttft: 'TTFT (バッチ prefill)',
      ttftSub: 'バッチ全体の Prompt 処理時間',
      tpot: 'TPOT (decode 1 step)',
      throughput: 'スループット',
      costPer1m: '推定 $/1M 出力 tok',
      computeBound: '演算律速',
      memoryBound: '帯域律速',
    },
    roofline: {
      sectionTitle: '02 · 両対数 Roofline モデル',
      sectionDesc:
        '演算強度（HBM から転送する 1 バイトあたりの FLOP 数）によって、帯域律速か演算律速かが決まります。バッチサイズを右へ動かすと、Decode 点がリッジポイントへ向かって上昇します。',
      xAxis: '演算強度 (FLOP / byte)',
      yAxis: '実行スループット (TFLOPS)',
      nominalRoof: 'データシート上限',
      effectiveRoof: '実効上限 (MFU / 帯域利用率)',
      ridgePoint: '実効リッジ',
      prefill: 'Prefill',
      decode: 'Decode',
      hint: 'プロット上をホバーすると、その演算強度における理論・実効上限を表示します。',
      activeExperts: 'MoE 推定読込重み率',
      hoverLabel: 'AI',
      ceilLabel: '上限',
    },
    attention: {
      sectionTitle: '03 · Attention KV 共有アーキテクチャ比較',
      sectionDesc:
        '長文コンテキストでは、KV キャッシュがデコード帯域の支配的要因になります。Q ヘッド間で K/V を共有するか、MLA で低ランク潜在ベクトルへ圧縮することでトークンあたりバイト数を大きく削減できます。',
      mhaTitle: 'MHA',
      mhaSub: '各 Q に専用 K/V',
      gqaTitle: 'GQA',
      gqaSub: 'Q グループで K/V 共有',
      mqaTitle: 'MQA',
      mqaSub: '全 Q で 1 組の K/V 共有',
      mlaTitle: 'MLA',
      mlaSub: '圧縮潜在 + RoPE Key',
      comparisonTitle: 'アーキテクチャ別 KV 容量比較（現在の精度・コンテキスト）',
      bytesPerTok: '1 トークンあたり',
      totalKvForCtx: 'batch × ctx 合計 KV',
    },
    paged: {
      sectionTitle: '04 · PagedAttention vs 連続 KV 割り当て',
      sectionDesc:
        '最大長分の連続領域を事前確保すると、リクエスト内部に未使用の末尾領域が残り、空き領域も細切れの断片になります。16 トークン単位のページングでは必要時のみ確保し、外部断片化を完全に解消します。',
      step: '1 ステップ',
      addReq: 'リクエスト追加',
      play: '自動再生',
      pause: '一時停止',
      reset: 'リセット',
      contigTitle: '連続予約割り当て（max_len を事前確保）',
      pagedTitle: 'ページブロックプール（16 トークン / ブロック）',
      used: '使用トークン',
      internalWaste: '内部断片化',
      externalWaste: '外部断片化',
      totalWaste: 'プール無駄率',
      completed: '完了数',
      rejected: '拒否数',
      peakConcurrent: '最大同時処理',
      freeSlot: '空き',
      reservedTail: '予約済・未使用末尾',
      externalGap: '外部ギャップ',
      stepLabel: 'ステップ',
      poolNote: '決定論的比較：512 トークン（16 トークン × 32 ブロック）、同一リクエスト列。',
    },
    caveats: {
      title: 'モデルの前提と制約事項',
      formulaTitle: '主要数式',
      items: [
        {
          heading: 'Dense Tensor Core ピーク値のみ使用',
          body: 'GPU 仕様は 2:4 スパースの公称値を除外しています。NVIDIA が公開している H100 での TensorRT-LLM の実測値と比べると、出力トークンあたりの推定時間は毎秒 2 リクエストで 14.5%（6 条件の中央値）、公開されている全 36 条件で 30.5% 短く出ます。',
        },
        {
          heading: 'カーネル起動・通信遅延は未考慮',
          body: '解析 Roofline には Python ディスパッチ、TP 間の NCCL All-Reduce 遅延（L40S/L4/4090 などの PCIe 構成で顕著）、ページテーブル参照コストは含まれていません。',
        },
        {
          heading: 'ランタイム・活性値の近似',
          body: 'オーバーヘッドは CUDA コンテキスト 1 GiB 固定枠と 2,048 トークン窓のチャンク prefill 活性バッファから近似しています。',
        },
        {
          heading: 'MoE ルーティングとスライディングウィンドウ',
          body: 'DeepSeek-V3 の decode 読込重みは一様ルーティング 1 - (1 - K/E)^B で推定しています。Gemma 2 はフルアテンションの上界値です。',
        },
        {
          heading: '対象外の最適化技術',
          body: '投機的デコード、Prefix キャッシング、Prefill/Decode 分離プール、FlashAttention タイリング IO は本解析モデルの対象外です。',
        },
      ],
      footerNote: 'MA ZIYE による独立した解析ツール。仕様値は公開モデル構成とハードウェアデータシートに基づきます。時間単価は例なので、実際の価格に置き換えてください。',
    },
  },
};
