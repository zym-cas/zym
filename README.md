# Zym (`v0.3.0`)

> **状态：开源（MIT License）** — 纯 Rust 编写、零 C/C++ FFI 核心依赖的高性能跨平台**符号计算（CAS）+ 可微 DAE + 模拟 IC / RF / 电力电子仿真内核**，原生支持 Native 多核 SIMD（AVX2 / AVX-512）、WebGPU (`wgpu`/WGSL) 与 `wasm32`。

Zym 已演进至 **`v0.3.0`**：在完整符号计算内核（表达式规范化、位打包多元多项式、因式分解、模 GCD、精确/符号/稀疏电路线性代数、符号微积分、Gröbner 基与 FGLM、规则重写、多层 JIT 数值求值、中缀/LaTeX 双向语法）之上，进一步交付了领域无关的隐式 Index-1 可微 DAE 引擎（`zym-dae`）与全栈模拟/RF/电源仿真与 $O(1)$ 离散伴随引擎（`zym-circuit`），并通过统一 Rust 门面 `zym`、Python 绑定 `zym-py`（`import zym`）与 WebAssembly 绑定 `zym-wasm` 提供三端一致 API。

---

## 1. 核心架构特点

- **极致紧凑、热冷分离的扁平内存模型 (`zym-core`)**
  - **`Node8`（8 B POD，`repr(C)`）**：`payload: u32 + arity: u16 + flags: u8 + op: u8`，每条 64 B 缓存行精确装载 8 个节点；子节点存放于独立连续 `ChunkedVec<ExprId>` 数组，支持 $O(1)$ 随机访问与无锁并发读取。
  - **`NodeMeta`（16 B 冷 SoA）**：`hash64`、`feat_mask`、`n_trig`、`n_ops` 独立存储，避免遍历热路径污染缓存行，同时为规则引擎提供 $O(1)$ 门控与代价度量。
  - **`Coeff8`（8 B Tagged）**：直接内联 62-bit 有符号整数（±(2^62−1)）与 30/32-bit 小有理数；溢出时自动提升至基于纯 Rust `malachite-nz` 的 `BigArena`，运算结果回落范围后自动降级回内联表示。
  - **零分配规范化与确定性 Hash Consing**：`Add`/`Mul` 的展平、排序与合并在线程本地暂存区原地完成（缓存命中严格 0 次堆分配）；全局规范序由 `(op, hash64, structural_cmp)` 唯一决定，与构造/线程顺序无关。
  - **双区回收与零泄漏保证**：`BaseRegion` / `ScratchRegion` 隔离 + 线程本地可复用私有 Arena 池，在重写、代数、微积分与 Gröbner 管线结束后一键清空临时节点与大数槽位，确保托管调用 `base_big_delta == 0`。
- **统一 Rust 门面 (`crates/zym`)**：`Context`（隔离 Arena + 假设作用域 + 解析/Gröbner/批量化简/多输出编译）、`Expr`（四组合运算符 + `i32`/`i64` 标量、全套化简/电路折叠/微积分/AST 只读内省）、`Matrix`/`IntMatrix`（含 `eigenvals` 与 HNF/SNF/LLL）、lock-free `CompiledProgram` 与零分配 `RealSweepSession`/`ComplexSweepSession`/`ComplexSoaSweepSession`，并通过 `zym::dae` 与 `zym::circuit` 直接暴露可微 DAE 与全栈 SPICE/RF/电源求解器；`prelude` 一行导入，`raw` 直通底层引擎 crate，纯 Rust 零 C/C++ FFI。
- **可扩展语义侧表 (`Op::Ext`) 与三值假设系统**：不膨胀 8 B `Node8`，通过侧表承载 `Assumptions` / `ask` / `refine`（三值逻辑 `True` / `False` / `Unknown`）、区间/集合，以及严格诚实的惰性微积分节点（`Limit` / `Integral` / `Sum` / `Order`）。
- **异构算力与无痛跨平台**：核心数据结构均为定长 POD，零指针追逐；CPU 侧结合 AVX2/AVX-512/FMA 与持久工作池，GPU 侧基于 `wgpu`/WGSL 单 `CommandEncoder` 批提交与常驻显存池；15 个库 crate 中的 12 个 Rust 引擎/门面 crate 均支持 `wasm32-unknown-unknown --no-default-features` 零警告编译且默认不引入 `wgpu` 或 `rayon`（`zym-gpu` 依赖原生 wgpu，`zym-py` 为原生 Python 扩展，`zym-wasm` 为独立的 `wasm-bindgen` 门禁，支持 `full` 与 `circuit-lite` 双规格）。

---

## 2. 工作区拓扑（15 个库 crate）

```text
           ┌──────────────────┐   ┌──────────────────┐   ┌──────────────────┐
           │   zym-calculus   │   │   zym-groebner   │   │   zym-circuit    │
           │ 级数/极限/积分/和 │   │ Buchberger/F4/FGLM│  │ SPICE/EKV/HB/PSS │
           └────────┬─────────┘   └────────┬─────────┘   └────┬──────┬──────┘
                    │                      │                  │      │
                    │                      │         ┌────────▼──┐   │
                    │                      │         │  zym-dae  │   │
                    │                      │         │ Index-1 DAE│  │
                    │                      │         └────┬──────┘   │
            ┌───────┴──────────┬───────────┴──────────────┼──────────┘
            ▼                  ▼                          ▼
    ┌───────────────┐  ┌───────────────┐          ┌───────────────┐
    │   zym-rules   │  │  zym-linalg   │          │    zym-jit    │
    │ AC/Fu/化简/求导│  │ 稠密/稀疏MNA/  │          │ 扁平SSA/SIMD/ │
    └───────┬───────┘  │ 符号矩阵/HNF  │          │ WGSL 求值后端 │
            │          └───────┬───────┘          └───────┬───────┘
            ▼                  │                          │
    ┌───────────────┐          │                          │
    │  zym-factor   │◄─────────┘                          │
    │ 因式分解/模GCD │                                    │
    └───────┬───────┘                                     │
            ▼                                             │
    ┌───────────────┐          ┌───────────────┐          │
    │   zym-poly    │─────────►│    zym-gpu    │◄─────────┘
    │ 位打包多变多项式│          │ wgpu/WGSL 内核 │
    └───────┬───────┘          └───────┬───────┘
            └──────────────┬───────────┘
                           ▼
                   ┌───────────────┐   ┌───────────────┐
                   │   zym-core    │◄──│  zym-syntax   │
                   │ Arena/Coeff8  │   │ 中缀/LaTeX 双向 │
                   └───────────────┘   └───────────────┘
```

| Crate | 核心职责 | `wasm32` (`--no-default-features`) |
| --- | --- | --- |
| `zym-core` | `Node8`/`NodeMeta`/`ExprId`/`Coeff8`/`BigArena`、分块无锁读 Arena、分片 Hash Consing、双区 `Base`/`Scratch`、持久工作池、`Op::Ext`（含 `ExtKind::Parallel` + `HAS_PARALLEL` 特征位）与 `Assumptions`；零分配规范 `Arena::parallel`（展平/排序/谐波合并） | PASS |
| `zym-poly` | FLINT 式位打包 `MPoly`/`NmodMPoly`、Johnson 堆/稠密数组/Kronecker/NTT 乘法、精确除法、子结果式/结式/判别式、Sturm 实根隔离、Aberth–Ehrlich 复数求根 | PASS |
| `zym-factor` | 一元 $\mathbb{F}_p[x]$ 与 $\mathbb{Z}[x]$（`u64` 平衡 Hensel 树 + van Hoeij 迹格 LLL）因式分解、多元 $\mathbb{Z}$ 分解（模无平方证书 + 30-bit 单素数模路径 + Wang LCC）、Brown/Zippel/稠密二元 GCD | PASS |
| `zym-linalg` | 精确稠密 `det`/`solve`（Bareiss / 多模并行波 / Dixon）、稀疏电路 MNA 静态消元计划与传递函数求解（含共享实/复 LU 分解与转置求解原语）、一般符号矩阵 `SymMatrix`（`det`/`rref`/`solve`/`inv`/`charpoly`）、整数矩阵 `HNF`/`SNF`/`LLL` | PASS |
| `zym-gpu` | `wgpu` 上下文与常驻显存池、单 `CommandEncoder` 融合 Stockham NTT、GPU 基数排序稀疏多项式乘、常驻批量模 LU 与 WGSL 批量求值（含无头 CPU 回退） | Native / WebGPU |
| `zym-jit` | `Instr8`（8 B）扁平 SSA 指令流、拓扑 CSE / CPE / 线性扫描槽位复用、骨架哈希缓存、Tier 0–2（标量 / SIMD 解释器 / WGSL）与复数 Bode 扫频；`ExtKind::Parallel` 原生 SSA 降级；溢出/下溢安全的 `Hypot2` / `LogSumExp2` 稳定算子（标量、`f64x4`、AVX2+FMA、复数 SoA、WGSL） | PASS |
| `zym-rules` | 特征位门控判别网、迭代式 AC 匹配器、严格零膨胀 `simplify_fast` 与多线程批量化简 `simplify_fast_batch`、Fu 三角化简策略 DAG、`expand`/`cancel`/`apart`/`together`/`factor_expr`/`diff`/`solve`；电路并联 `expand_parallel`/`fold_parallel` 与 SymPy 级 `powsimp`/`powdenest`/`logcombine`/`expand_log`/`radsimp`/`sqrtdenest`/`nsimplify` | PASS |
| `zym-syntax` | 中缀与 LaTeX 双向解析/打印（无损 round-trip、`||`/`\parallel` 电路并联、`parallel(...)` 结构逃逸、深度/栈预算守卫）、完整 `Op::Ext` 覆盖与 `Pretty`/`Canonical` 显示序 | PASS |
| `zym-calculus` | 脱离 Arena 的 $O(n^2)$ 递推 Taylor/Laurent/Puiseux 幂级数、记忆化 Gruntz 极限、阶梯式积分（表/$u$-代换/Hermite/Rothstein–Trager/分部/带奇点守卫定积分）、Faulhaber 与 Gosper 求和 | PASS |
| `zym-groebner` | `Lex`/`GrLex`/`GRevLex`/`Block` 单项式序、Gebauer–Möller 约化 Buchberger、AVX2 Montgomery A/B/C/D 分块 F4（$\mathbb{F}_p$ 与打包原语整数 $\mathbb{Q}$）、FGLM 零维转换与多项式方程组求解 | PASS |
| `zym-dae` | 领域无关半显式仿射线性 + 模板非线性隐式 Index-1 DAE 引擎：`SteadyPlan`（PTC + `safe_pivot_order`）、`LinearizedFreqPlan`（耦合稳态→频域伴随）、`TransientPlan`（`Bdf1`/`Trapezoidal`/`Bdf2` + Rannacher + 纯线性 1–2 LU 快速路径）、`DiscreteAdjointPlan`（`LinearSharedLu`/`CachedLu`/`TrajectoryRecompute`/`BinomialCheckpoint`）、`reduce_index_baumgarte`、8 通道双 YMM AVX2 批量求值 | PASS |
| `zym-circuit` | 全栈 SPICE `.cir` 前端（`.subckt`/`.param`/`.model`/`.op/.dc/.ac/.tran/.noise/.hb/.shooting/.pss`）与可微物理仿真引擎：电荷守恒非线性电容、互感 `K`、平滑开关 `S`、4 端 EKV 2.6/3.0 + PIML-EKV、方程签名 `KernelTemplate` 实例化、耦合 DC→AC/DC→Noise 伴随、单音/双音 HB（`RealFft2DPlan` + GMRES + `OIP3`/`IMD3` VJP）、驱动 HB-PAC/PXF/HB-PNOISE、自激振荡器 PSS + PPV 相位噪声、断点对齐 Shooting PSS（Floquet 乘子 + 3-pass 周期伴随） | PASS |
| `zym` | 统一 Rust 门面（零样板 API）：`Context`、`Expr`、`Matrix`、`IntMatrix`、lock-free `CompiledProgram`、零分配 `*SweepSession`、`zym::circuit`、`zym::dae`、`prelude` 与 `raw`；纯 Rust、默认零 `wgpu` 与零 `rayon` | PASS |
| `zym-py` | PyO3 Python 绑定（`import zym`）：全套 CAS、Buffer Protocol 零拷贝 `SweepSession`、`DaeBuilder`/`DaeModel`（GIL 释放）、`NonlinearDcPlan` / `NonlinearTransientPlan` / `HbPacPlan` / `AutonomousHbPlan` / `HbPnoisePlan` / `AutonomousPnoisePlan` / `TwoToneHbPlan` / `ShootingPssPlan`；`[features] default = []`（`extension-module` 仅由 `pyproject.toml` 开启） | Native only（不参与 `wasm32` 门禁） |
| `zym-wasm` | `wasm-bindgen` WebAssembly 绑定：`ZymContext`/`ZymProgram` 零拷贝 `Float64Array` 扫频 + WGSL 描述符、全套电路 RF/电源/SPICE 计划、`ZymDaeBuilder`/`ZymDaeModel`（`dae` feature）；提供 `full`（含 calculus/groebner/dae）与 `circuit-lite`（`--no-default-features`，`zym-groebner == zym-calculus == zym-dae == rayon == wgpu == 0`） | `wasm32` 门禁目标（`full` / `circuit-lite`） |

### 2.1 三端能力矩阵（`v0.3.0`）

| 能力域 | Rust (`zym`) | Python (`zym-py`) | Wasm (`zym-wasm` `full`) | Wasm (`zym-wasm` `circuit-lite`) |
| --- | :---: | :---: | :---: | :---: |
| 符号计算 / 化简 / 因式分解 / 矩阵特征值 | ✅ | ✅ | ✅ | ✅（核心表达式与矩阵） |
| Gröbner 基 / 微积分（级数/极限/积分/求和） | ✅ | ✅ | ✅ | ❌（按设计裁剪） |
| 零拷贝 JIT 扫频 + WGSL 着色器导出 | ✅ | ✅（Buffer Protocol） | ✅（`Float64Array` + WebGPU） | ✅（`Float64Array` + WebGPU） |
| 领域无关可微 Index-1 DAE（`zym-dae`） | ✅（`zym::dae`） | ✅（`DaeBuilder`/`DaeModel`） | ✅（`ZymDaeBuilder`/`ZymDaeModel`） | ❌（按设计裁剪） |
| SPICE `.cir` / DC / AC / 瞬态 / `.noise` / EKV + 伴随 | ✅（`zym::circuit`） | ✅ | ✅ | ✅ |
| 驱动 HB / HB-PAC / HB-PNOISE / 自激 PSS & PPV | ✅ | ✅ | ✅ | ✅ |
| 双音 HB (`OIP3`/`IMD3`) & Shooting PSS (Floquet) | ✅ | ✅ | ✅ | ✅ |

---

## 3. 性能实测概览

测试环境：AMD Ryzen 7 8845H（8C/16T），WSL2 Linux，rustc 1.100.0（`opt-level = 3, lto = "thin", codegen-units = 1`）。所有跨库数据均采用**隔离新进程 Best-of-5** 与统一规范校验和验证（**0 失配**）。

### 3.1 11 库全景横评汇总（7 大领域，37 测试族，820 对）

详细数据见 `docs/compare/benchmark-2026-11-25-full-landscape.md`（比值 = `zym / ref`，`< 1.0` 表示 Zym 更快；参考库均为单线程运行，`zym-1t` 为公平单核对比；gmpy2 行已按 2026-11-27 的 malachite-nz 0.15 升级重新测量）：

| 参考库 | 交集对数 | `zym-1t` 几何平均 | `zym-16t` 几何平均 | `1t` 胜场 | 备注 |
| --- | --- | --- | --- | --- | --- |
| FLINT 3.6 (`python-flint`) | 52 | **0.962×** | **0.719×** | 21/52 | Domain B 0.465×；Domain D 见下方 `p5d3`/`p5d4` 更新 |
| Symbolica 3.0.2 | 73 | **0.400×** | **0.321×** | 50/73 | 含新增 `katsura5_fp` 与多项式求解；微积分级数 6/6 全胜（0.020×） |
| Alkahest 3.14.0 | 20 | **0.327×** | **0.237×** | 19/20 | 共享 DAG 批量求值 1t 快 10.3×、16t 快 83.6× |
| Giac 2.1.0 | 83 | **0.249×** | **0.207×** | 65/83 | 微积分 19/19 全胜（0.086×）、Gröbner 8/8 全胜（0.064×） |
| NumPy 2.3.5 | 6 | **0.109×** | **0.036×** | 5/6 | 百万点 JIT 求值 16t 仅 4.39 ms（快 15.5×） |
| SymEngine 0.15.0 | 35 | **0.085×** | **0.064×** | 30/35 | 规则重写与级数全面领先 |
| SimpliPy 0.15.0.dev2 | 1 | **0.078×** | **0.077×** | 1/1 | 1 万条语料化简（见下方 `p5d4` 16t 更新至 5.81 ms） |
| GinacSym 1.0.7 | 42 | **0.060×** | **0.047×** | 39/42 | 跨领域领先约 16× |
| msolve 0.11.0 | 8 | **0.026×** (净 **0.054×**) | **0.026×** | 7/8 | 扣除 1.72 ms CLI 启动地板后仍大幅领先 |
| SymPy 1.14.0 | 96 | **0.012×** | **0.011×** | 89/96 | 跨领域领先约 83×；覆盖最广，兼作主要语义对照 |
| gmpy2 2.3.2 | 3 | **0.913×** | **0.908×** | 1/3 | malachite 0.15 SIMD FFT；131 Kbit 0.54×，16 Kbit 1.29×（见 `docs/compare/benchmark-2026-11-27-malachite-015.md`） |

### 3.2 最新优化与多核扩展亮点（`p5d3` & `p5d4`）

全景横评后的三轮定向优化（`docs/compare/benchmark-2026-11-25-p5d3.md`、`docs/compare/benchmark-2026-11-26-p5d4.md`、`docs/compare/benchmark-2026-11-27-malachite-015.md`）：

* **大整数乘法 (`bigint_mul`)**：`malachite-nz` 0.4.22 → 0.15.0（`wide` SIMD + lazy reduction），1t 131 Kbit **`0.095 ms`**（gmpy2 `0.177 ms` 的 **`0.54×`**，反超 1.86×）；1t 三项几何均值 **`1.699× → 0.913×`**，16 Kbit 也压到 **`1.29×`**。

* **批量符号化简 (`simplify_fast_10k`)**：1t `28.17 ms` → 16t **`5.81 ms`**（4.85× 多核加速，对比 Symbolica `0.061×`、Alkahest `0.084×`）。
* **大矩阵精确行列式 (`det_z`)**：16t 在 `n = 48 / 64 / 96 / 128` 全面反超 FLINT；`n = 128` 达 **`3.03 ms`**（7.07× 多核加速，对比 FLINT `0.612×`、GIAC `0.602×`）。
* **F4 Gröbner 基 (`groebner_fp`)**：`cyclic4_fp` **`9.9 µs`**、`katsura4_fp` **`~100 µs`**（`0.54×` Symbolica）、`katsura5_fp` **`1.08 ms`**（反超 msolve 净耗时 `0.79×`）、`katsura6_fp` 16t **`14.72 ms`**。
* **三角化简 (`trig_morrie/trigsimp`)**：`343.5 µs` → **`6.59 µs`**（52.1× 提速）。
* **内存与零泄漏**：全部 4 套托管泄漏审计（`algebra` / `rules` / `calculus` / `groebner_linalg`）均保持 `base_big_delta == 0`，峰值 RSS 在 **6–32 MB** 区间。

### 3.3 Phase 6A 新增能力

* **`zym-syntax` 双向语法层**：中缀与 LaTeX 无损 round-trip；默认以 `parallel(a, b, ...)` 表示并联，电路预设下 `||` 与 `\parallel` 直接读写 `ExtKind::Parallel`；`||` 优先级严格位于 `+` 与 `*` 之间（`R1 + R2 || R3 == R1 + (R2 || R3)`），分数与加法支路自动加括号。
* **`ExtKind::Parallel` 与电路并联化简**：`zym-core` 提供零分配规范构造 `Arena::parallel`（嵌套展平、`NaN`/`0`/`oo` 语义、确定性排序、同支路谐波合并）；`zym-jit` 将其直接降级为 `k` 个 `Recip` + `k-1` 个 `Add` + 末尾 `Recip`；`zym-rules::circuit` 的 `fold_parallel` 在导纳域把 `R1*R2/(R1+R2)`、`R/(1+s*R*C)`、`R1*(R2+s*L)/(R1+R2+s*L)` 等折回 `R1 || R2` / `R || (1/(s*C))` / `R1 || (R2 + s*L)`，并用符号出现次数与数值分支守卫拒绝 `1/(R1+R2)`、分压器等误折叠。
* **`Hypot2` / `LogSumExp2` 稳定算子**：`zym-jit` 识别单位系数结构 `sqrt(Σ x_i^2)` 与 `log(Σ exp(x_i))`，降级为平衡二叉 `Hypot2`/`LogSumExp2` 指令；标量、`f64x4`、AVX2+FMA、复数 SoA（wide4/AVX2）与 WGSL（F32/F64，按需内联 `zym_hypot2`/`zym_lse2`）语义一致；`hypot(3e200, 4e200) = 5e200`、`log(exp(1000)+exp(1000)) = 1000 + ln 2` 均无溢出，`sqrt((1e200)^2 + (1e200 i)^2) = 0`；非单位系数 `c*x^2` 不触发折叠，保护 `SkeletonCache` 常量槽位替换。

### 3.4 Phase 6D 新增能力：零拷贝 Wasm + WebGPU 绑定 (`zym-wasm`)

* **完整 JS/TS 符号 API**：`ZymContext` / `ZymExpr` / `ZymMatrix` / `ZymIntMatrix` 与 `zym-py` 等价（camelCase），所有二元运算均为 `&self` + `&ZymExpr` 借用，JS 侧操作数不会被移动或置空；跨 `ZymContext` 混用抛出明确 `JsError`。
* **零拷贝数值扫描**：`ZymProgram.createRealSession/createComplexSession/createComplexSoaSession` 在创建时一次性分配 Wasm 线性内存中的输入/输出平面，`runParams` 原地调用 Phase 6C.1 的 `eval_multi_*_into` 内核（0 次堆分配）；`varView(i)`/`outView()` 每次返回基于**当前** `memory.buffer` 的新 `Float64Array`，1,000 次参数更新不触发任何 `memory.grow()`，`close()` 前的视图永不失效。
* **`wasm32` `simd128` 复数内核**：`wide::f64x4` 无 `simd128` 后端，`zym-jit` 新增 `#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]` 的双通道 `f64x2` 复数内核（100k 点三输出 Bode 扫描 **1.33×**，SoA **1.34×**）；实数路径经 A/B 验证 2-lane 反而更慢，保持原 4-lane 内核，原生与无 `simd128` 的 `wasm32` 构建完全不变。
* **零回读 WebGPU**：`emitWgsl(precision?)` / `wgslDescriptor(precision?)` 输出 `@binding(0/1/2/3)` 直写式着色器与结构化描述符，`crates/zym-wasm/js/webgpu_bode.mjs` 演示常驻 `GPUBuffer` + 每帧仅更新参数缓冲的浏览器渲染路径（Wasm 内不链接 `wgpu`）。

### 3.5 `v0.3.0` 亮点：可微 DAE、模拟 IC 与 RF / 电力电子仿真

| 领域 / 里程碑 | 基准或验证任务 | Zym 实测结果 | 对比 / 门禁基准 | 详细报告 |
| --- | --- | --- | --- | --- |
| **`zym-dae` (D1+D2)** | 64-corner Cart-Pole 50 步 `BDF2` | AVX2 **`383.23 µs`** / AVX-512 **`380.46 µs`** | **`2.77×`** vs scalar (`1.06 ms`) | [zym-dae-d2](docs/compare/zym-dae-d2-2026-12.md) |
| **`zym-dae` (D1+D2)** | 1,000 节点 Black-Scholes PDE (`templates=1`) | 编译 **`5.82 ms`**, 前向 **`1.26 ms`**, 伴随 **`4.02 ms`** | SciPy IV 校准 **`10.48 ms`** (`1.94e-15`) | [zym-dae-d2](docs/compare/zym-dae-d2-2026-12.md) |
| **`zym-dae` (D2)** | SciPy `L-BFGS-B` Cart-Pole 50 步轨迹优化 | **`4.97 ms`**（`nit=40`, 损失降 **`1008.0×`**） | 5-pt FD 校验 `< 1e-8` | [zym-dae-d2](docs/compare/zym-dae-d2-2026-12.md) |
| **模拟 IC / PDK (C12h–O1)** | 120-FET 6-flavor EKV HB 编译 | **`42.61–44.51 ms`** (`dev_ssa=1, chg_ssa=1`) | 零 SSA 溢出 | [batch-c13](docs/perf/batch-c13-pac-pss-2026-12.md) |
| **模拟 IC / PDK (O1)** | Sky130 `01v8` 32T Op-Amp 全局优化 + OSM | **`1.198 mW`** (`TT`), **100% TT/FF/SS 达标** | **`-31.8%`** 功耗，**`1,447×`** vs BSIM4-only | [opamp-32t](docs/compare/opamp-32t-global-optimization-2026-12.md) |
| **HB-PAC / PXF (C13)** | 混频器 64 频点扫描 + 耦合 HB→PAC VJP | `H=7`: **`1.56 ms`** 前向 / **`2.18 ms`** VJP | **`5,768×`** vs `ngspice-47` 瞬态 | [batch-c13](docs/perf/batch-c13-pac-pss-2026-12.md) |
| **自激振荡器 PSS (C13)** | LC VCO 周期稳态 + SciPy `L-BFGS-B` 调谐 | $\nabla f_{\text{osc}}$ 开销 **`3.4%`** (`0.051 ms`), 调谐 **`24.86 ms`** | `f_osc` 误差 `6.01e-14` | [batch-c13](docs/perf/batch-c13-pac-pss-2026-12.md) |
| **HB-PNOISE & PPV (C13+)** | 尾偏置 LC VCO `2.4 GHz` 相位噪声优化 | **`303.94 ms`** (`44` iters), $\mathcal{L}(1\text{ MHz})$ **`-9.76 dB`** | 精确匹配 Leeson / Hajimiri–Lee | [batch-c13plus](docs/perf/batch-c13plus-pnoise-2026-12.md) |
| **双音 HB (C14)** | `2.400/2.401 GHz` LNA/PA `OIP3` 联合优化 | **`232.13 ms`** (**`+7.48 dB`** OIP3), **`0.95 ms`** 单点 | **`433–483×`** vs `ngspice-47` | [batch-c14](docs/perf/batch-c14-two-tone-hb-2026-12.md) |
| **Shooting PSS (C15)** | 500 kHz Buck 变换器联合尺寸优化 | **`100.21 ms`** (**`+7.40%`** 效率: `85.43%`) | **`506–1,953×`** vs `ngspice-47` (Buck/Boost/Flyback) | [batch-c15](docs/perf/batch-c15-shooting-pss-2026-12.md) |
| **跨引擎对拍** | `ngspice-47` Suites 1–10 全量回归 | **253 / 253 PASS** | 涵盖 DC/AC/Tran/Noise/EKV/HB/PAC/PNOISE/HB2/Shooting | [run_parity.py](benchmarks/compare/circuit_parity/run_parity.py) |

### 3.6 快速上手示例（Rust / Python / Wasm）

**Rust (`zym` + `zym::dae`)**：

```rust
use zym::prelude::*;

let ctx = Context::new();
let (s, r, c) = (ctx.symbol("s"), ctx.symbol("R"), ctx.symbol("C"));
let h = ctx.parse_circuit("R || (1/(s*C))").unwrap().fold_parallel();
let program = ctx.compile(&[h.clone(), h.diff(&r).simplify()], &[s], &[r, c]).unwrap();
let mut sweep = program.create_complex_session(3);
sweep.var_mut(0)[0] = [0.0, 1.0];
sweep.run_params(&[1e3, 1e-9]).unwrap();
```

**Python (`import zym`)**：

```python
import numpy as np, zym

# 零拷贝 SPICE / RF / Shooting PSS 与 SciPy L-BFGS-B 无缝衔接
plan = zym.ShootingPssPlan.from_spice(netlist_str, params=["l_val", "c_val", "r_on", "duty"])
```

**WebAssembly (`zym-wasm`)**：

```js
import { ZymContext, ZymDaeBuilder } from "zym-wasm";
const ctx = new ZymContext();
const expr = ctx.parseCircuit("R1 || R2").foldParallel();
```

---

## 4. 构建、测试与验证命令

### 基础开发门禁（提交前必跑）

```bash
# 1. 格式与零警告检查（工具链 1.100.1）
cargo +1.100.1 fmt --all --check
cargo +1.100.1 check --workspace --all-targets
cargo +1.100.1 check -p zym --no-default-features
cargo +1.100.1 check -p zym-dae --no-default-features

# 2. 全工作区测试（Debug + Release + Doc-test）
cargo +1.100.1 test --workspace
cargo +1.100.1 test --workspace --release
cargo +1.100.1 test --doc -p zym
cargo +1.100.1 run --release -p zym --example circuit_bode

# 3. 12-Crate WebAssembly 编译与依赖隔离检查（需安装 wasm32-unknown-unknown target）
cargo +1.100.1 check --target wasm32-unknown-unknown --no-default-features \
  -p zym-core -p zym-poly -p zym-factor -p zym-linalg -p zym-jit \
  -p zym-rules -p zym-calculus -p zym-groebner -p zym-syntax \
  -p zym-dae -p zym-circuit -p zym
# `zym` / `zym-wasm` (`circuit-lite`) 不得拉入 wgpu/rayon/groebner/calculus/dae
cargo +1.100.1 tree --target wasm32-unknown-unknown -p zym --no-default-features | grep -c wgpu  # 0
cargo +1.100.1 tree --target wasm32-unknown-unknown -p zym-wasm --no-default-features

# 4. zym-wasm 门禁：4 套 Node 包与端到端测试（需 wasm-bindgen CLI 0.2.130, wasm-opt, Node.js）
cd crates/zym-wasm && ./build-pkg.sh && ./build-pkg.sh --profile circuit-lite
node crates/zym-wasm/tests/node_suite.mjs

# 5. 7 项热路径零分配红线校验（发生非零分配会 panic）
cargo +1.100.1 test --release -p zym-circuit --test c15_zero_alloc
cargo +1.100.1 test --release -p zym-circuit --test c14_zero_alloc
cargo +1.100.1 test --release -p zym-circuit --test c13_zero_alloc
cargo +1.100.1 test --release -p zym-circuit --test ekv_zero_alloc
cargo +1.100.1 test --release -p zym-circuit --test hb_zero_alloc
cargo +1.100.1 test --release -p zym-dae --test dae_zero_alloc
cargo +1.100.1 bench --bench arena_intern

# 6. Python 轮子、pytest 与 ngspice-47 253/253 跨引擎对拍
maturin build --release -m crates/zym-py/Cargo.toml -o target/wheels
pytest crates/zym-py/tests/
python3 benchmarks/compare/circuit_parity/run_parity.py
```

### 微基准与跨库对拍

```bash
# 各领域微基准（`cargo bench` 不带参数可全跑；详见 benchmarks/README.md）
cargo bench --bench mpoly_mul
cargo bench --bench gpu_ntt_radix
cargo bench --bench modular_gcd_linalg
cargo bench --bench jit_eval
cargo bench --bench rules_simplify
cargo bench --bench circuit_mna
cargo bench --bench calculus
cargo bench --bench groebner_linalg
cargo bench --bench syntax
cargo bench --bench circuit_simp
cargo bench --bench nonlinear_dc
cargo bench --bench nonlinear_transient

# 单项快速运行 cross_bench（示例）
cargo run --release --example cross_bench -- --only-case calc_series,groebner_fp

# 校验与门禁评分
python3 benchmarks/compare/verify_p5ab.py <results_dir>
python3 benchmarks/compare/score_p5ab.py <full_results_dir> <isolated_results_dir>
```

---

## 5. AI Agent 协作指南与不可违背红线

任何接手本仓库的开发者或 AI Agent，在修改代码前必须先了解以下约束：

### 必读上下文文档

1. `docs/design.md` — 总体设计说明与勘误。
2. `docs/research/00-synthesis.md` — 竞品源码调研综合结论、内存布局 ADR 与反模式清单。
3. 最新基准基线：`docs/compare/benchmark-2026-11-25-full-landscape.md` 与 `docs/compare/benchmark-2026-11-26-p5d4.md`。

### 架构与工程硬红线

1. **核心布局不可破坏（编译期 `const assert` 锁定）**：
* `size_of::<Node8>() == 8`、`size_of::<ExprId>() == 4`、`size_of::<Coeff8>() == 8`、`size_of::<NodeMeta>() == 16`、`size_of::<Slot8>() == 8`、`size_of::<Nmod>() == 56`、`size_of::<FourierPrime>() == 24`、`align_of::<Shard>() == 128`。
* 严禁修改 `crates/zym-core/` 的核心节点布局；若非修复明确 Bug，不要改动 `zym-core`。


2. **纯 Rust 与来源合规**：
* 核心 crate 严禁引入 C/C++ FFI（如 `gmp-sys`/`flint-sys`）。
* 不得复制或移植 copyleft / source-available 参考库源码（FLINT LGPL-3.0、GiNaC/GinacSym GPL-3.0、Giac GPL、msolve GPL、CUMODP GPL、Symbolica Source-Available）。
* 仅允许从 permissive 许可来源移植少量规则/测试表并保留版权与许可声明（当前仅 SymPy BSD-3-Clause 的 `trigsimp`/Fu 规则表）；其余算法必须基于公开数学文献独立实现。

3. **显式栈与确定性**：
* 所有 DAG 遍历必须使用显式堆栈（`Vec<Frame>`），禁止无界递归。
* 规范序必须基于内容哈希与结构比较，严禁按 `ExprId` 分配顺序排序；所有并行路径在 `RAYON_NUM_THREADS=1` 与 `16` 下必须产出规范等价结果。

4. **零泄漏与诚实数学语义**：
* 所有高层入口必须在私有 Arena / `ScratchScope` 中完成中间计算，确保托管泄漏测试 `base_big_delta == 0`、`scratch_*_delta == 0`。
* 遇到不可判定符号（`Tri::Unknown`）、内部极点或非初等积分/求和时，必须返回规范惰性 `Op::Ext` 节点，严禁猜测闭式解。

5. **性能变更必须 A/B 举证**：
* 优化需使用 `perf stat -e instructions`（抗主机负载漂移）+ 交错新进程 Best-of-5 验证，并保留原始日志；负收益实验一律回滚。
* 涉及多核并行的代码与 `Cargo.toml` 依赖必须妥善处理 `wasm32` 条件编译。

---

## 6. 目录结构速览

```text
zym/
├── Cargo.toml                 # Workspace 配置与 release / wasm-release profile
├── CHANGELOG.md               # 版本发布说明（v0.2.1 / v0.3.0）
├── crates/                    # 15 个库 crate（12 个纯 Rust 引擎/门面 + GPU + Python/Wasm 绑定）
│   ├── zym-core/
│   ├── zym-poly/
│   ├── zym-gpu/
│   ├── zym-factor/
│   ├── zym-linalg/
│   ├── zym-jit/
│   ├── zym-rules/
│   ├── zym-calculus/
│   ├── zym-groebner/
│   ├── zym-syntax/
│   ├── zym-dae/               # 领域无关可微 Index-1 DAE 引擎（D1 + D2）
│   ├── zym-circuit/           # SPICE / EKV / 噪声 / HB / PAC / PNOISE / 双音 HB / Shooting PSS
│   ├── zym/                   # 统一 Rust 门面（含 zym::dae 与 zym::circuit）
│   ├── zym-py/                # PyO3 Python 绑定（maturin）
│   └── zym-wasm/              # wasm-bindgen WebAssembly 绑定（full & circuit-lite）
├── benches/                   # Criterion 微基准（按领域命名，登记于根 Cargo.toml）
├── examples/                  # 可运行示例
│   ├── cross_bench.rs         # 统一跨库对拍入口（Rust）
│   └── python/                # uv 项目：`uv sync` 自动构建 zym 并安装 numpy/sympy
│       ├── zym_python_demo.py # `import zym` 端到端示例：符号/电路/零拷贝求值/参数扫描
│       └── zym_vs_sympy_demo.py # `sympy_compat` 与 SymPy 同进程并排对比：输出/等价性/耗时
├── benchmarks/                # 跨库 harness / ngspice-47 对拍 / Sky130 Op-Amp 优化脚本
└── docs/
    ├── design.md
    ├── perf/                  # 各批次性能与零分配门禁报告
    ├── releases/              # 发布检查清单（v0.3.0-checklist.md）
    ├── research/              # 8 份竞品源码调研报告
    └── compare/               # 各里程碑性能报告与 11 库全景报告
```

---

## 7. 版本里程碑进度（至 `v0.3.0`）

* [x] **Phase 1–5**：`zym-core`、`zym-poly`、`zym-gpu`、`zym-factor`、`zym-linalg`、`zym-rules`、`zym-jit`、`zym-calculus`、`zym-groebner` 及 11 库全景横评
* [x] **Phase 6 (`v0.2.0` / `v0.2.1`)**：`zym-syntax`、`zym`、`zym-py`、`zym-wasm` 三端统一 API、C7–C11 电路伴随与 HB、`O2–O5`/`R3` 符号核（1,357/1,357 语料）
* [x] **Batch D1 + D2**：领域无关可微 Index-1 DAE 引擎 `zym-dae`、8 通道双 YMM AVX2 修复、三端 API 暴露与 `zym_linalg::sparse` 共享去重
* [x] **Batch C12–C12i + O1**：`.noise` / `K` / `S`、4 端光滑 EKV 2.6/3.0 + PIML-EKV、`KernelTemplate` 实例化、`safe_pivot_order` + 延迟抛光 PTC、32T Sky130 `01v8` Op-Amp 全局优化与 BSIM4 空间映射 sign-off
* [x] **Batch C13 / C13+ / C14 / C15**：驱动 HB-PAC/PXF、自激振荡器 PSS、HB-PNOISE 与 PPV 相位噪声、双音 HB (`OIP3`/`IMD3`)、断点对齐 Shooting PSS（Floquet + 周期伴随），以及 `ngspice-47` Suites 1–10 **253/253 PASS**

**`v0.3.0` 已达成：符号计算、通用可微 Index-1 DAE 与模拟 IC / RF / 电力电子全栈仿真及三端绑定全部交付。**

---

## 8. 许可证

本项目采用 [MIT License](LICENSE) 发布，Copyright (c) 2026 ToddZZF。

