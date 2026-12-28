# pratt-bytecode-vm

A zero-dependency compiler toolchain and stack-based virtual machine written in pure Python 3. It implements a single-pass lexical scanner, a **Pratt (top-down operator precedence) parser**, a semantically sound **AST optimization pass**, a **binary `.pbc` bytecode serializer**, a disassembler, and a guarded **stack VM** with execution tracing and an interactive REPL.

## Compilation Pipeline

```mermaid
flowchart LR
    Src["Source Text (.pratt)"] --> Lex["Lexer\n(Tokens + Line/Col)"]
    Lex --> Parse["Pratt Parser\n(AST Program)"]
    Parse --> Opt["AST Optimizer\n(Fold + Dead-Branch Prune)"]
    Opt --> Comp["Bytecode Compiler\n(CodeObject Chunks)"]
    Comp --> Bin["Binary Codec\n(PVM1 .pbc)"]
    Comp --> VM["Stack Virtual Machine\n(Frames + Trace + Guards)"]
    Bin --> VM
```

## Highlights

- **Pratt Operator-Precedence Parsing**: Clean separation of null denotations (`nud`) and left denotations (`led`) with explicit left/right binding powers for right-associative exponentiation (`**`), chained assignment (`=`), unary precedence (`-2 ** 2 == -4`), and postfix calls.
- **Shared Optimizer & VM Semantics**: `prattvm/ops.py` provides one canonical implementation for truthiness, strict `bool` vs `int` equality (`true != 1`), and arithmetic/string operators so compile-time constant folding never diverges from runtime behavior.
- **Lexical Block Scoping & Stack Frames**: Compiles module globals alongside slot-indexed local variables, nested block shadowing, `while` loops with `break`/`continue`, recursive/mutually recursive functions, and short-circuiting `and`/`or` jumps (`JUMP_IF_FALSE_OR_POP`, `JUMP_IF_TRUE_OR_POP`).
- **Compact `.pbc` Binary Format**: Serializes nested `CodeObject` trees, UTF-8 strings, IEEE-754 floats, and arbitrary-precision integers with a validated `PVM1` header.
- **Execution Guards & Trace Debugger**: Configurable `max_steps` and `max_call_depth` prevent runaway loops or infinite recursion, while `--trace` emits instruction-level stack snapshots.

## Language & Precedence Reference

Comments use `# single-line` and `/* multi-line */`. Statements support `let`, `fn`, `if` / `else if` / `else`, `while`, `break`, `continue`, `return`, and block scopes `{ ... }`.

| Precedence (Low -> High) | Operators | Associativity | Binding Power `(lbp, rbp)` |
| --- | --- | --- | --- |
| Assignment | `=` | Right | `(10, 9)` |
| Logical OR | `or`, `\|\|` | Left | `(20, 21)` |
| Logical AND | `and`, `&&` | Left | `(30, 31)` |
| Equality | `==`, `!=` | Left | `(40, 41)` |
| Comparison | `<`, `<=`, `>`, `>=` | Left | `(50, 51)` |
| Additive | `+`, `-` | Left | `(60, 61)` |
| Multiplicative | `*`, `/`, `//`, `%` | Left | `(70, 71)` |
| Unary Prefix | `-`, `!`, `not` | Right | `rbp = 80` |
| Exponentiation | `**` | Right | `(90, 89)` |
| Function Call | `callee(args...)` | Left (Postfix) | `(100, 0)` |

Built-in functions: `print`, `abs`, `min`, `max`, `len`, `str`, `int`, `float`, `type`, `assert`.

## Quick Start

### Evaluate Inline Code

```bash
python -m prattvm eval "fn fib(n) { if (n <= 1) { return n; } return fib(n - 1) + fib(n - 2); } fib(10)" --disasm --stats
```

### Compile to Binary `.pbc` & Execute

```bash
python -m prattvm compile program.pratt -o program.pbc --stats
python -m prattvm disasm program.pbc
python -m prattvm run program.pbc --trace
```

### Interactive REPL

```bash
python -m prattvm repl
```

REPL commands: `:help`, `:disasm` (toggle bytecode dump), `:opt` (toggle AST optimizer), `:vars`, `:reset`, `:quit`.

### Python API

```python
from prattvm import compile_source, run_source, disassemble

result = run_source("""
fn gcd(a, b) {
    while (b != 0) {
        let t = a % b;
        a = b;
        b = t;
    }
    return a;
}
gcd(84, 30);
""")
print(result)  # 6

compiled = compile_source("2 + 3 * 4 ** 2")
print(compiled.stats)
print(disassemble(compiled.code))
```

## Design & Complexity Notes

- **Lexing & Pratt Parsing**: Both execute in linear $O(n)$ time over source length / token count, with zero backtracking.
- **Optimization Pass**: Single $O(|AST|)$ bottom-up traversal folds safe constant expressions (leaving division by zero and oversized exponents for runtime checks) and eliminates statically known `if` / `while` dead branches.
- **Bytecode Execution**: Local variables resolve to direct array indices (`LOAD_LOCAL` / `STORE_LOCAL` in $O(1)$) instead of hash-table lookups; short-circuit operators avoid evaluating dead right-hand operands.

## Running Tests

```bash
python -m unittest discover -s tests -t . -v
```

## License

[MIT](LICENSE)
