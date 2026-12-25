import re
import sys
from pathlib import Path

_CI_DIR = Path(__file__).resolve().parent
if str(_CI_DIR) not in sys.path:
    sys.path.insert(0, str(_CI_DIR))
from _generate_pyi_cpp import (  # noqa: E402
    BracketTracker as BracketTracker,
    build_cpp_function_index as build_cpp_function_index,
    parse_m_def_statement as parse_m_def_statement,
    parse_cpp_signature as parse_cpp_signature,
    split_cpp_parameters as split_cpp_parameters,
    parse_parameter_declaration as parse_parameter_declaration,
)


def extract_m_def_statements(root_path):
    """
    Scan all c files under root_path and extract all m.def(...) statements.
    """
    results = []
    extensions = {'.hpp', '.cpp', '.h', '.cc'}

    for file_path in Path(root_path).rglob('*'):
        if file_path.suffix.lower() not in extensions:
            continue
        if not file_path.is_file():
            continue

        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
        except Exception as e:
            print(f'Failed to read file {file_path}: {e}')
            continue

        m_def_list = []
        lines = content.splitlines(keepends=True)
        i = 0
        while i < len(lines):
            line = lines[i]
            if 'm.def(' in line:
                # Check if it's a comment
                stripped = line.lstrip()
                if stripped.startswith('//') or stripped.startswith('/*'):
                    i += 1
                    continue

                # Try to match the complete m.def(...) call
                paren_count = 0
                j = i
                found_start = False
                while j < len(lines):
                    current_line = lines[j]
                    for k, char in enumerate(current_line):
                        if char == '(':
                            if not found_start and re.search(r'm\.def\s*\(', current_line[:k+1]):
                                found_start = True
                            if found_start:
                                paren_count += 1
                        elif char == ')':
                            if found_start:
                                paren_count -= 1
                                if paren_count == 0:
                                    # Found complete statement
                                    full_stmt = ''.join(lines[i:j+1]).rstrip()
                                    m_def_list.append(full_stmt)
                                    i = j
                                    break
                    if paren_count <= 0 and found_start:
                        break
                    j += 1
                else:
                    pass
            i += 1

        if m_def_list:
            results.append({
                'file': str(file_path),
                'm_def_statements': m_def_list
            })

    return results


def parse_mdef_and_attach_cpp_signatures(item, func_index):
    """
    Enhance item by parsing m.def and extracting C++ function signature from global index
    """
    statements_with_parsed_signatures = []

    for stmt in item['m_def_statements']:
        parsed = parse_m_def_statement(stmt,)
        cpp_func_name = parsed.get('cpp_function_name')

        cpp_sig = None
        if cpp_func_name and cpp_func_name in func_index:
            cpp_sig = func_index[cpp_func_name]
        else:
            if not parsed['is_lambda']:
                print(f'Warning: C++ function "{cpp_func_name}" not found in any .cpp file')

        parsed['cpp_signature'] = cpp_sig
        statements_with_parsed_signatures.append({
            'raw': stmt,
            'parsed': parsed
        })

    return {
        'm_def_statements': statements_with_parsed_signatures
    }


def extract_cpp_signature_details(item):
    """
    For each m.def entry in item, parse cpp_signature to extract return type and parameter details.
    """
    statements_with_parsed_signatures = []
    for stmt_info in item['m_def_statements']:
        parsed = stmt_info['parsed']
        cpp_sig = parsed.get('cpp_signature')

        cpp_params_info = None
        if cpp_sig:
            try:
                cpp_params_info = parse_cpp_signature(cpp_sig)
            except Exception as e:
                print(f'Failed to parse C++ signature: {e}')

        parsed['cpp_parsed_signature'] = cpp_params_info
        statements_with_parsed_signatures.append({
            'raw': stmt_info['raw'],
            'parsed': parsed
        })

    return {
        'm_def_statements': statements_with_parsed_signatures
    }


def cpp_type_to_python_type(cpp_type: str) -> str:
    if not cpp_type:
        return 'Any'

    original = cpp_type.strip()
    if not original:
        return 'Any'

    # Remove C++ specifiers that don't affect Python type
    cleaned = re.sub(r'\b(static|inline|constexpr|thread_local|extern|mutable|const|volatile|endif)\b', '', original)
    cleaned = cleaned.replace('&', '').replace('*', '').strip()
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()

    # Handle void
    if cleaned == 'void':
        return 'None'

    # Handle template types — ORDER MATTERS! Must come before internal type checks.

    # std::pair<T1, T2>
    if cleaned.startswith('std::pair<'):
        inner = cleaned[10:-1].strip()  # len('std::pair<') == 10
        args = split_template_args(inner)
        if len(args) == 2:
            t1 = cpp_type_to_python_type(args[0])
            t2 = cpp_type_to_python_type(args[1])
            return f'tuple[{t1}, {t2}]'
        else:
            print(f'Warning: std::pair with unexpected number of args: {cleaned}')
            return 'Any'

    # std::tuple<T1, T2, ...>
    if cleaned.startswith('std::tuple<'):
        inner = cleaned[11:-1].strip()  # len('std::tuple<') == 11
        args = split_template_args(inner)
        py_types = [cpp_type_to_python_type(arg) for arg in args]
        return f"tuple[{', '.join(py_types)}]"

    # std::vector<T>
    if cleaned.startswith('std::vector<'):
        inner = cleaned[12:-1].strip()  # len('std::vector<') == 12
        args = split_template_args(inner)
        if len(args) == 1:
            inner_py = cpp_type_to_python_type(args[0])
            return f'list[{inner_py}]'
        else:
            print(f'Warning: std::vector with unexpected args: {cleaned}')
            return 'Any'

    # std::optional<T>
    if cleaned.startswith('std::optional<'):
        inner = cleaned[14:-1].strip()  # len('std::optional<') == 14
        args = split_template_args(inner)
        if len(args) == 1:
            inner_py = cpp_type_to_python_type(args[0])
            return f'Optional[{inner_py}]'
        else:
            print(f'Warning: std::optional with unexpected args: {cleaned}')
            return 'Any'

    # std::string
    if re.search(r'\bstd::string\b', original):
        return 'str'

    # C-style strings: char*, const char*, char[], etc.
    if re.search(r'\b(?:const\s+)?char\s*[\*\[]', original):
        return 'str'

    # Boolean
    if re.search(r'\bbool\b', cleaned):
        return 'bool'

    # Integer types (including fixed-width and common aliases)
    if re.search(r'\b(int|long|short|size_t|ssize_t|ptrdiff_t|'
                 r'int8_t|int16_t|int32_t|int64_t|'
                 r'uint8_t|uint16_t|uint32_t|uint64_t)\b', cleaned):
        return 'int'

    # Floating-point
    if re.search(r'\b(float|double|long\s+double)\b', cleaned):
        return 'float'

    # torch::Tensor
    if re.search(r'\btorch::Tensor\b', original):
        return 'torch.Tensor'

    # Unrecognized type
    print(f'Warning: Unrecognized C++ type: {original}')
    return 'Any'


def split_template_args(template_args: str):
    """
    Split template arguments, e.g., 'int, std::vector<float>' → ['int', 'std::vector<float>']
    """
    if not template_args.strip():
        return []
    args = []
    current = []
    tracker = BracketTracker()

    for ch in template_args:
        if ch in '()[]{}<>':
            tracker.update(ch)
        if ch == ',' and tracker.is_top_level():
            args.append(''.join(current).strip())
            current = []
        else:
            current.append(ch)

    if current:
        args.append(''.join(current).strip())
    return args


def cpp_default_to_python_default(cpp_default: str):
    """
    Convert C++ default value string to valid Python expression string.
    """
    if not cpp_default:
        return 'None'

    s = cpp_default.strip()

    # Handle string literals: 'bf16' → 'bf16'
    # Match: starts and ends with unescaped double quotes
    string_match = re.match(r'^"([^"\\]*(?:\\.[^"\\]*)*)"$', s)
    if string_match:
        return s

    # Handle boolean literals
    if s == 'false':
        return 'False'
    if s == 'true':
        return 'True'

    # Handle null-like values: nullptr, nullopt, NULL, etc.
    if s in ('nullptr', 'NULL') or 'nullopt' in s:
        return 'None'

    # Handle std::tuple<int, int>({128, 128}) → (128, 128)
    tuple_match = re.match(r'std::tuple\s*<[^>]*>\s*\(\s*({.*?})\s*\)', s)
    if tuple_match:
        inner = tuple_match.group(1)  # {128, 128}
        inner_py = inner.replace('{', '(').replace('}', ')')
        return inner_py

    # Handle std::make_tuple(1, 2, 3) → (1, 2, 3)
    make_tuple_match = re.match(r'std::make_tuple\s*\(\s*(.*?)\s*\)', s)
    if make_tuple_match:
        inner = make_tuple_match.group(1)
        # Ensure it's a valid tuple even with one element: add comma if needed?
        # But in C++ default args, it's usually multi-element, so we assume valid.
        return f'({inner})'

    # Handle std::vector<int>({1,2,3}) → [1, 2, 3]
    vector_match = re.match(r'std::vector\s*<[^>]*>\s*\(\s*({.*?})\s*\)', s)
    if vector_match:
        inner = vector_match.group(1)
        inner_py = inner.replace('{', '[').replace('}', ']')
        return inner_py

    # Handle numeric literals: integers and floats
    if re.match(r'^[+-]?\d+$', s):  # integer
        return s
    if re.match(r'^[+-]?\d*\.\d+([eE][+-]?\d+)?$', s):  # float
        return s

    # Fallback: unrecognized → warn and return None
    print(f'Warning: Unrecognized default value: {s}')
    return 'None'


def generate_pyi_function(item_entry):
    parsed = item_entry['parsed']
    py_name = parsed['python_function_name']

    if parsed.get('is_lambda'):
        return f'def {py_name}(*args, **kwargs) -> Any: ...'

    sig_info = parsed.get('cpp_parsed_signature')
    default_args = parsed.get('default_args', {})

    if not sig_info:
        return f'def {py_name}(*args, **kwargs) -> Any: ...'

    return_type = cpp_type_to_python_type(sig_info['return_type'])
    params = sig_info['parameters']
    num_params = len(params)

    # Build parameter list
    param_lines = []
    for i in range(num_params):
        param_info = params[i] if i < len(params) else {'type': 'Any', 'name': f'arg{i}'}
        param_type = cpp_type_to_python_type(param_info['type'])
        param_name = param_info['name'] or f'arg{i}'

        # Replace invalid Python identifiers (e.g., keywords)
        if param_name in {'def', 'class', 'from', 'import', 'None', 'True', 'False'}:
            param_name = f'{param_name}_'

        # Check for default value
        if i in default_args:
            cpp_default = default_args[i]
            py_default = cpp_default_to_python_default(cpp_default)
            param_str = f'    {param_name}: {param_type} = {py_default}'
        else:
            param_str = f'    {param_name}: {param_type}'

        param_lines.append(param_str)

    if param_lines:
        params_block = ',\n'.join(param_lines)
        func_def = f'def {py_name}(\n{params_block}\n) -> {return_type}: ...'
    else:
        func_def = f'def {py_name}() -> {return_type}: ...'

    return func_def


def generate_pyi_file_content(enhanced_results, module_name: str = 'my_module'):
    function_decls = []
    has_optional = False
    has_torch = False
    has_numpy = False

    for item in enhanced_results:
        for stmt in item['m_def_statements']:
            try:
                decl = generate_pyi_function(stmt)
                function_decls.append(decl)

                if 'Optional[' in decl:
                    has_optional = True
                if 'torch.Tensor' in decl:
                    has_torch = True
                if 'numpy.ndarray' in decl or 'py::array' in str(stmt):
                    has_numpy = True
            except Exception as e:
                func_name = stmt['parsed'].get('python_function_name', 'unknown')
                function_decls.append(f'# ERROR: failed to generate stub for {func_name}: {e}')

    imports = ['from typing import Any']
    if has_optional:
        imports[0] += ', Optional'

    if has_torch:
        imports.append('import torch')
    if has_numpy:
        imports.append('import numpy')

    lines = [f'# Stubs for module: {module_name}', '']
    lines.extend(imports)
    lines.append('')
    lines.append('')

    for decl in function_decls:
        lines.append(decl)
        lines.append('')
        lines.append('')

    return '\n'.join(lines)


def generate_pyi_file(name, root, output_dir='.'):
    func_index = build_cpp_function_index(root)
    results = extract_m_def_statements(root)

    cpp_results = []
    for item in results:
        enhanced_item = parse_mdef_and_attach_cpp_signatures(item, func_index)
        cpp_item = extract_cpp_signature_details(enhanced_item)
        cpp_results.append(cpp_item)

    pyi_content = generate_pyi_file_content(cpp_results, module_name=name)

    output_path = Path(output_dir) / f'{name}.pyi'
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(pyi_content)

    print(f'.pyi file generated: {output_path}')
