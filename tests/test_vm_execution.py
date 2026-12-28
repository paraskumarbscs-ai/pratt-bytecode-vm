"""Unit tests for stack VM execution, recursion, builtins, and error guards."""

from __future__ import annotations

import io
import unittest

from prattvm import VMRuntimeError, VirtualMachine, compile_source, run_source


class VMExecutionTests(unittest.TestCase):
    def test_arithmetic_precedence_and_strings(self) -> None:
        self.assertEqual(run_source("2 + 3 * 4 ** 2"), 50)
        self.assertEqual(run_source("-2 ** 2"), -4)
        self.assertEqual(run_source("(-2) ** 2"), 4)
        self.assertEqual(run_source("17 // 5"), 3)
        self.assertEqual(run_source("17 % 5"), 2)
        self.assertEqual(run_source('"a" < "b" and "hi " + "there" == "hi there"'), True)
        self.assertEqual(run_source("true == 1"), False)
        self.assertEqual(run_source("true != 1"), True)

    def test_lexical_block_shadowing_and_loops(self) -> None:
        src = """
        let x = 10;
        {
            let x = x + 5;
            assert(x == 15);
        }
        let total = 0;
        let i = 0;
        while (i < 5) {
            i = i + 1;
            let j = 0;
            while (j < 4) {
                j = j + 1;
                if (j == 2) { continue; }
                if (j == 4) { break; }
                total = total + 1;
            }
        }
        x * 100 + total;
        """
        # 5 outer iterations * 2 inner increments (j=1, j=3) = 10
        self.assertEqual(run_source(src), 1010)

    def test_recursion_mutual_recursion_and_first_class_functions(self) -> None:
        src = """
        fn fib(n) {
            if (n <= 1) { return n; }
            return fib(n - 1) + fib(n - 2);
        }
        fn is_even(n) {
            if (n == 0) { return true; }
            return is_odd(n - 1);
        }
        fn is_odd(n) {
            if (n == 0) { return false; }
            return is_even(n - 1);
        }
        fn apply_twice(f, val) {
            return f(f(val));
        }
        fn inc(n) { return n + 1; }
        fn no_return() { let y = 1; }

        assert(no_return() == null);
        assert(is_even(8) and !is_odd(8));
        fib(10) + apply_twice(inc, 40);
        """
        self.assertEqual(run_source(src), 97)

    def test_builtins_and_stdout(self) -> None:
        buf = io.StringIO()
        src = """
        print("vals:", abs(-7), min(5, 2, 9), max(5, 2, 9), len("pratt"));
        print(str(null), int("42"), float("3.5"), type(print), type(true));
        """
        res = run_source(src, stdout=buf)
        self.assertIsNone(res)
        self.assertEqual(
            buf.getvalue(),
            "vals: 7 2 9 5\nnull 42 3.5 builtin bool\n",
        )

    def test_runtime_errors_and_execution_guards(self) -> None:
        error_cases = [
            ("1 / 0;", "Division by zero"),
            ("1 // 0;", "Floor division by zero"),
            ("1 % 0;", "Modulo by zero"),
            ("-true;", "Unary '-' requires a number"),
            ('"a" - "b";', "unsupported"),
            ("missing_var;", "Undefined variable"),
            ("typo = 5;", "Cannot assign undefined variable"),
            ("let x = 5; x();", "not callable"),
            ("fn f(a) { return a; } f(1, 2);", "expects 1 argument"),
            ('int("abc");', "Cannot convert"),
            ("assert(false, 'boom');", "boom"),
        ]
        for src, expected_substr in error_cases:
            with self.subTest(source=src):
                with self.assertRaises(VMRuntimeError) as ctx:
                    run_source(src)
                self.assertIn(expected_substr, str(ctx.exception))

        with self.assertRaises(VMRuntimeError):
            run_source("while (true) {}", max_steps=100)

        with self.assertRaises(VMRuntimeError):
            run_source("fn inf(n) { return inf(n + 1); } inf(0);", max_call_depth=16)

    def test_trace_logging(self) -> None:
        compiled = compile_source("let a = 3; a + 4;")
        vm = VirtualMachine(trace=True)
        result = vm.execute(compiled.code)
        self.assertEqual(result, 7)
        self.assertGreater(len(vm.trace_log), 3)
        self.assertEqual(vm.trace_log[0].function, "<module>")


if __name__ == "__main__":
    unittest.main()
