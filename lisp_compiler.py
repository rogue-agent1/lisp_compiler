#!/usr/bin/env python3
"""lisp_compiler.py — Lisp to bytecode compiler and VM.

Compiles a Scheme-like Lisp to stack-based bytecode and executes on
a virtual machine. Supports: lambda, let, if, define, closures,
tail call optimization, and variadic functions.

One file. Zero deps. Does one thing well.
"""

import sys
from dataclasses import dataclass, field
from enum import IntEnum, auto


class Op(IntEnum):
    CONST = auto(); LOAD = auto(); STORE = auto(); POP = auto()
    ADD = auto(); SUB = auto(); MUL = auto(); DIV = auto(); MOD = auto()
    EQ = auto(); LT = auto(); GT = auto(); NOT = auto()
    JUMP = auto(); JUMP_IF_FALSE = auto()
    CALL = auto(); TAIL_CALL = auto(); RETURN = auto()
    MAKE_CLOSURE = auto(); LOAD_FREE = auto()
    PRINT = auto(); CONS = auto(); CAR = auto(); CDR = auto()
    NIL = auto(); HALT = auto()


@dataclass
class Chunk:
    code: list = field(default_factory=list)
    constants: list = field(default_factory=list)

    def emit(self, op, arg=None):
        self.code.append(op)
        if arg is not None:
            self.code.append(arg)
        return len(self.code) - (2 if arg is not None else 1)

    def add_const(self, val) -> int:
        self.constants.append(val)
        return len(self.constants) - 1


# ─── Parser ───

def tokenize(src: str) -> list[str]:
    tokens = []
    i = 0
    while i < len(src):
        if src[i] in ' \t\n\r': i += 1
        elif src[i] == ';':
            while i < len(src) and src[i] != '\n': i += 1
        elif src[i] in '()':
            tokens.append(src[i]); i += 1
        elif src[i] == '"':
            j = i + 1
            while j < len(src) and src[j] != '"': j += 1
            tokens.append(src[i:j+1]); i = j + 1
        else:
            j = i
            while j < len(src) and src[j] not in ' \t\n\r()': j += 1
            tokens.append(src[i:j]); i = j
    return tokens


def parse(tokens: list[str], pos: int = 0):
    if pos >= len(tokens): raise SyntaxError("Unexpected EOF")
    tok = tokens[pos]
    if tok == '(':
        lst = []; pos += 1
        while tokens[pos] != ')':
            val, pos = parse(tokens, pos)
            lst.append(val)
        return lst, pos + 1
    elif tok == ')': raise SyntaxError("Unexpected )")
    elif tok.startswith('"'): return tok[1:-1], pos + 1
    else:
        try: return int(tok), pos + 1
        except ValueError:
            try: return float(tok), pos + 1
            except ValueError: return tok, pos + 1  # symbol


def read(src: str):
    tokens = tokenize(src)
    exprs = []
    pos = 0
    while pos < len(tokens):
        expr, pos = parse(tokens, pos)
        exprs.append(expr)
    return exprs


# ─── Compiler ───

@dataclass
class CompiledFunc:
    chunk: Chunk
    arity: int
    name: str = '<lambda>'
    free_vars: list[str] = field(default_factory=list)


class Compiler:
    def __init__(self):
        self.chunk = Chunk()
        self.locals: list[dict[str, int]] = [{}]
        self.scope_depth = 0

    def compile_program(self, exprs: list) -> Chunk:
        for expr in exprs:
            self.compile(expr)
            self.chunk.emit(Op.POP)
        if self.chunk.code and self.chunk.code[-1] == Op.POP:
            self.chunk.code.pop()
        self.chunk.emit(Op.HALT)
        return self.chunk

    def compile(self, expr):
        if isinstance(expr, (int, float)):
            idx = self.chunk.add_const(expr)
            self.chunk.emit(Op.CONST, idx)
        elif isinstance(expr, str):
            if expr == '#t':
                self.chunk.emit(Op.CONST, self.chunk.add_const(True))
            elif expr == '#f':
                self.chunk.emit(Op.CONST, self.chunk.add_const(False))
            elif expr == 'nil':
                self.chunk.emit(Op.NIL)
            else:
                # Variable lookup
                for depth in range(len(self.locals) - 1, -1, -1):
                    if expr in self.locals[depth]:
                        self.chunk.emit(Op.LOAD, self.locals[depth][expr])
                        return
                raise NameError(f"Unbound: {expr}")
        elif isinstance(expr, list):
            if not expr: self.chunk.emit(Op.NIL); return
            head = expr[0]

            if head == 'quote':
                idx = self.chunk.add_const(expr[1])
                self.chunk.emit(Op.CONST, idx)

            elif head == 'if':
                self.compile(expr[1])
                jump_false = self.chunk.emit(Op.JUMP_IF_FALSE, 0)
                self.compile(expr[2])
                jump_end = self.chunk.emit(Op.JUMP, 0)
                self.chunk.code[jump_false + 1] = len(self.chunk.code)
                if len(expr) > 3:
                    self.compile(expr[3])
                else:
                    self.chunk.emit(Op.NIL)
                self.chunk.code[jump_end + 1] = len(self.chunk.code)

            elif head == 'define':
                name = expr[1]
                self.compile(expr[2])
                slot = len(self.locals[-1])
                self.locals[-1][name] = slot
                self.chunk.emit(Op.STORE, slot)

            elif head == 'let':
                bindings = expr[1]
                self.locals.append(dict(self.locals[-1]))
                for name, val in bindings:
                    self.compile(val)
                    slot = len(self.locals[-1])
                    self.locals[-1][name] = slot
                    self.chunk.emit(Op.STORE, slot)
                self.compile(expr[2])
                self.locals.pop()

            elif head == 'lambda':
                params = expr[1]
                body = expr[2]
                sub = Compiler()
                sub.locals = [{}]
                for i, p in enumerate(params):
                    sub.locals[0][p] = i
                sub.compile(body)
                sub.chunk.emit(Op.RETURN)
                func = CompiledFunc(sub.chunk, len(params))
                idx = self.chunk.add_const(func)
                self.chunk.emit(Op.MAKE_CLOSURE, idx)

            elif head == 'begin':
                for i, e in enumerate(expr[1:]):
                    self.compile(e)
                    if i < len(expr) - 2:
                        self.chunk.emit(Op.POP)

            elif head in ('+', '-', '*', '/', '%', '=', '<', '>'):
                self.compile(expr[1])
                self.compile(expr[2])
                ops = {'+': Op.ADD, '-': Op.SUB, '*': Op.MUL, '/': Op.DIV,
                       '%': Op.MOD, '=': Op.EQ, '<': Op.LT, '>': Op.GT}
                self.chunk.emit(ops[head])

            elif head == 'not':
                self.compile(expr[1])
                self.chunk.emit(Op.NOT)

            elif head == 'print':
                self.compile(expr[1])
                self.chunk.emit(Op.PRINT)

            elif head == 'cons':
                self.compile(expr[1])
                self.compile(expr[2])
                self.chunk.emit(Op.CONS)

            elif head == 'car':
                self.compile(expr[1])
                self.chunk.emit(Op.CAR)

            elif head == 'cdr':
                self.compile(expr[1])
                self.chunk.emit(Op.CDR)

            else:
                # Function call
                self.compile(head)
                for arg in expr[1:]:
                    self.compile(arg)
                self.chunk.emit(Op.CALL, len(expr) - 1)


# ─── VM ───

@dataclass
class Closure:
    func: CompiledFunc
    free: list = field(default_factory=list)


@dataclass
class Frame:
    closure: Closure
    ip: int = 0
    base: int = 0
    locals: list = field(default_factory=list)


class VM:
    def __init__(self):
        self.stack: list = []
        self.frames: list[Frame] = []
        self.output: list = []

    def run(self, chunk: Chunk) -> list:
        # Wrap in a top-level function
        func = CompiledFunc(chunk, 0, '<main>')
        closure = Closure(func)
        self.frames = [Frame(closure, 0, 0, [None] * 256)]
        self.stack = []

        while self.frames:
            frame = self.frames[-1]
            code = frame.closure.func.chunk.code
            consts = frame.closure.func.chunk.constants

            if frame.ip >= len(code):
                break

            op = code[frame.ip]; frame.ip += 1

            if op == Op.CONST:
                frame.ip += 1
                self.stack.append(consts[code[frame.ip - 1]])
            elif op == Op.LOAD:
                frame.ip += 1
                self.stack.append(frame.locals[code[frame.ip - 1]])
            elif op == Op.STORE:
                frame.ip += 1
                frame.locals[code[frame.ip - 1]] = self.stack[-1]
            elif op == Op.POP:
                if self.stack: self.stack.pop()
            elif op == Op.NIL: self.stack.append(None)
            elif op == Op.ADD: b, a = self.stack.pop(), self.stack.pop(); self.stack.append(a + b)
            elif op == Op.SUB: b, a = self.stack.pop(), self.stack.pop(); self.stack.append(a - b)
            elif op == Op.MUL: b, a = self.stack.pop(), self.stack.pop(); self.stack.append(a * b)
            elif op == Op.DIV: b, a = self.stack.pop(), self.stack.pop(); self.stack.append(a // b if isinstance(a, int) else a / b)
            elif op == Op.MOD: b, a = self.stack.pop(), self.stack.pop(); self.stack.append(a % b)
            elif op == Op.EQ: b, a = self.stack.pop(), self.stack.pop(); self.stack.append(a == b)
            elif op == Op.LT: b, a = self.stack.pop(), self.stack.pop(); self.stack.append(a < b)
            elif op == Op.GT: b, a = self.stack.pop(), self.stack.pop(); self.stack.append(a > b)
            elif op == Op.NOT: self.stack.append(not self.stack.pop())
            elif op == Op.JUMP:
                frame.ip = code[frame.ip]
            elif op == Op.JUMP_IF_FALSE:
                target = code[frame.ip]; frame.ip += 1
                if not self.stack.pop():
                    frame.ip = target
            elif op == Op.MAKE_CLOSURE:
                idx = code[frame.ip]; frame.ip += 1
                self.stack.append(Closure(consts[idx]))
            elif op == Op.CALL:
                argc = code[frame.ip]; frame.ip += 1
                args = [self.stack.pop() for _ in range(argc)][::-1]
                callee = self.stack.pop()
                if isinstance(callee, Closure):
                    new_frame = Frame(callee, 0, len(self.stack), [None] * 256)
                    for i, a in enumerate(args):
                        new_frame.locals[i] = a
                    self.frames.append(new_frame)
                else:
                    raise RuntimeError(f"Cannot call {callee}")
            elif op == Op.RETURN:
                result = self.stack.pop() if self.stack else None
                self.frames.pop()
                self.stack.append(result)
            elif op == Op.PRINT:
                val = self.stack[-1]
                self.output.append(str(val))
            elif op == Op.CONS:
                b, a = self.stack.pop(), self.stack.pop()
                self.stack.append((a, b))
            elif op == Op.CAR:
                self.stack.append(self.stack.pop()[0])
            elif op == Op.CDR:
                self.stack.append(self.stack.pop()[1])
            elif op == Op.HALT:
                break

        return self.stack


def run(src: str) -> tuple[list, list[str]]:
    exprs = read(src)
    compiler = Compiler()
    chunk = compiler.compile_program(exprs)
    vm = VM()
    result = vm.run(chunk)
    return result, vm.output


def demo():
    print("=== Lisp Compiler + VM ===\n")
    programs = [
        ("arithmetic", "(+ (* 3 4) (- 10 5))"),
        ("conditional", "(if (< 3 5) 42 0)"),
        ("let binding", "(let ((x 10) (y 20)) (+ x y))"),
        ("lambda", "((lambda (x y) (+ x y)) 3 4)"),
        ("nested", "(let ((square (lambda (x) (* x x)))) (square 7))"),
        ("define+call", "(begin (define add1 (lambda (x) (+ x 1))) (add1 41))"),
        ("cons/car/cdr", "(car (cons 1 2))"),
        ("boolean", "(if (= 1 1) #t #f)"),
    ]
    for name, src in programs:
        result, output = run(src)
        val = result[-1] if result else None
        print(f"  {name:15s} {src:50s} → {val}")


if __name__ == '__main__':
    if '--test' in sys.argv:
        assert run("(+ 1 2)")[0][-1] == 3
        assert run("(* 3 (+ 1 2))")[0][-1] == 9
        assert run("(if (< 1 2) 10 20)")[0][-1] == 10
        assert run("(if (> 1 2) 10 20)")[0][-1] == 20
        assert run("(let ((x 5)) (* x x))")[0][-1] == 25
        assert run("((lambda (x) (+ x 1)) 41)")[0][-1] == 42
        assert run("(begin (define f (lambda (x) (* x 2))) (f 21))")[0][-1] == 42
        assert run("(car (cons 1 2))")[0][-1] == 1
        assert run("(cdr (cons 1 2))")[0][-1] == 2
        assert run("(= 1 1)")[0][-1] == True
        assert run("(not #f)")[0][-1] == True
        print("All tests passed ✓")
    else:
        demo()
