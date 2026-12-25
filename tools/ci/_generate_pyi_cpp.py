import re
from pathlib import Path


def build_cpp_function_index(root_path):
    func_index = {}
    extensions = {'.cpp', '.cc', '.cxx', '.c', '.hpp', '.h'}

    pattern = re.compile(
        r'([\w:\s*<&>,\[\]\(\)]+?)'
        r'\s+'
        r'([a-zA-Z_][a-zA-Z0-9_:]*)'
        r'\s*\(',
    )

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

        # Remove the compile directives and comments
        lines = content.split('\n')
        clean_lines = [line for line in lines if not line.strip().startswith(('#', '//'))]
        content = '\n'.join(clean_lines)

        for match in pattern.finditer(content):
            return_type_part = match.group(1).strip()
            full_func_name = match.group(2).strip()

            if not return_type_part or not re.match(r'^[a-zA-Z_]', return_type_part):
                continue

            first_token = return_type_part.split()[0]
            if first_token in {'return', 'if', 'else', 'for', 'while', 'switch', 'case', 'throw', 'catch', 'auto'}:
                continue

            # Extract base name
            if '::' in full_func_name:
                base_name = full_func_name.split('::')[-1]
            else:
                base_name = full_func_name

            if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', base_name):
                continue

            # Find matching ')'
            paren_start = match.end() - 1
            paren_count = 0
            pos = paren_start
            while pos < len(content):
                ch = content[pos]
                if ch == '(':
                    paren_count += 1
                elif ch == ')':
                    paren_count -= 1
                    if paren_count == 0:
                        break
                    elif paren_count < 0:
                        pos = -1
                        break
                pos += 1
            else:
                continue

            if pos == -1:
                continue

            # Check context before match: should be at statement boundary
            match_start = match.start()
            context_before = content[max(0, match_start - 50):match_start]
            if context_before and re.search(r'[a-zA-Z0-9_]$', context_before.rstrip()):
                continue

            # Check for definition or header declaration
            is_header = file_path.suffix.lower() in {'.h', '.hpp', '.cuh'}
            after_paren = content[pos+1:pos+500]
            has_brace = '{' in after_paren
            has_semicolon = ';' in after_paren.split('{')[0]

            if has_brace or (is_header and has_semicolon):
                sig_start = match.start(1)
                full_signature = content[sig_start:pos+1].strip()
                if base_name not in func_index:
                    func_index[base_name] = full_signature

    return func_index


class BracketTracker:
    """Tracks C++ bracket nesting: () paren, [] bracket, {} brace, <> angle.

    Angle brackets count as template delimiters only at top level.
    """
    def __init__(self):
        self.paren = 0      # ()
        self.bracket = 0    # []
        self.brace = 0      # {}
        self.angle = 0      # <>

    def update(self, char: str):
        """
        Update internal counters based on the given character.
        """
        if char == '(':
            self.paren += 1
        elif char == ')':
            self.paren -= 1
        elif char == '[':
            self.bracket += 1
        elif char == ']':
            self.bracket -= 1
        elif char == '{':
            self.brace += 1
        elif char == '}':
            self.brace -= 1
        # Angle brackets < > are only treated as template delimiters
        # when not inside (), [], or {}
        elif char == '<' and self._in_top_level_of_other_brackets():
            self.angle += 1
        elif char == '>' and self.angle > 0 and self._in_top_level_of_other_brackets():
            self.angle -= 1

    def _in_top_level_of_other_brackets(self):
        """
        Check if not inside parentheses, square brackets, or braces (for correct template bracket recognition).
        """
        return self.paren == 0 and self.bracket == 0 and self.brace == 0

    def is_top_level(self):
        """
        Check if completely at top level (all bracket counters are zero).
        """
        return (self.paren == 0 and
                self.bracket == 0 and
                self.brace == 0 and
                self.angle == 0)


def parse_m_def_statement(m_def_str):
    result = {
        'python_function_name': None,
        'num_args': 0,
        'default_args': {},
        'is_lambda': False,
    }

    # Extract top-level arguments
    start = m_def_str.find('m.def(')
    if start == -1:
        raise ValueError(f'[{m_def_str}] Could not find m.def start position')

    paren_count = 0
    content_start = start + len('m.def(')
    content_end = -1
    for i in range(content_start, len(m_def_str)):
        ch = m_def_str[i]
        if ch == '(':
            paren_count += 1
        elif ch == ')':
            if paren_count == 0:
                content_end = i
                break
            else:
                paren_count -= 1
    if content_end == -1:
        raise ValueError(f'[{m_def_str}] m.def parentheses not closed')

    args_content = m_def_str[content_start:content_end]

    # Split arguments using BracketTracker
    args_list = []
    current = []
    tracker = BracketTracker()

    for ch in args_content:
        if ch in '()[]{}<>':
            tracker.update(ch)
        if ch == ',' and tracker.is_top_level():
            args_list.append(''.join(current).strip())
            current = []
        else:
            current.append(ch)

    if current:
        args_list.append(''.join(current).strip())

    if len(args_list) < 2:
        raise ValueError(f'[{m_def_str}] m.def has insufficient arguments')

    # Extract Python function name
    first = args_list[0].strip()
    str_match = re.match(r'^"([^"\\]*(?:\\.[^"\\]*)*)"', first)
    if str_match:
        result['python_function_name'] = str_match.group(1)
    else:
        raise ValueError(f'[{m_def_str}] m.def first argument should be a string literal')

    cpp_func_part = args_list[1].strip()
    if cpp_func_part.startswith('&'):
        cpp_func_part = cpp_func_part[1:].strip()

    if cpp_func_part.startswith('['):
        result['is_lambda'] = True
        result['cpp_function_name'] = None
    else:
        if '::' in cpp_func_part:
            cpp_func_name = cpp_func_part.split('::')[-1]
        else:
            cpp_func_name = cpp_func_part

        match = re.match(r'^([a-zA-Z_][a-zA-Z0-9_]*)', cpp_func_name)
        if match:
            result['cpp_function_name'] = match.group(1)
        else:
            result['cpp_function_name'] = cpp_func_name

    # Parse py::arg arguments
    py_args = args_list[2:]
    result['num_args'] = len(py_args)

    for idx, arg_expr in enumerate(py_args):
        expr = arg_expr.strip()
        # Find top-level '='
        eq_pos = -1
        p_depth = b_depth = br_depth = angle_depth = 0
        i = 0
        while i < len(expr):
            ch = expr[i]
            if ch == '(':
                p_depth += 1
            elif ch == ')':
                p_depth -= 1
            elif ch == '[':
                b_depth += 1
            elif ch == ']':
                b_depth -= 1
            elif ch == '{':
                br_depth += 1
            elif ch == '}':
                br_depth -= 1
            elif ch == '<' and p_depth == 0 and b_depth == 0 and br_depth == 0:
                angle_depth += 1
            elif ch == '>' and angle_depth > 0 and p_depth == 0 and b_depth == 0 and br_depth == 0:
                angle_depth -= 1
            elif ch == '=' and all(d == 0 for d in [p_depth, b_depth, br_depth, angle_depth]):
                eq_pos = i
                break
            i += 1

        if eq_pos != -1:
            default_val = expr[eq_pos + 1:].strip()
            if not default_val:
                raise ValueError(f'[{expr}] Default value is empty (arg {idx})')
            result['default_args'][idx] = default_val

    return result


def parse_cpp_signature(cpp_sig):
    """
    Parse a C++ function signature and extract return type, parameter types, and names.
    """
    if not cpp_sig or not cpp_sig.strip():
        return None

    # Find function name: last identifier before '('
    paren_pos = cpp_sig.find('(')
    if paren_pos == -1:
        return None

    before_paren = cpp_sig[:paren_pos].strip()
    if not before_paren:
        return None

    # Function name is the last word in before_paren (may include templates like func<int>)
    tokens = before_paren.split()
    if len(tokens) < 2:
        return None

    # Heuristic: function name is usually the last token (may include <>)
    return_type = ' '.join(tokens[:-1]).strip()

    # Now extract parameter list content
    param_list_str = cpp_sig[paren_pos+1:cpp_sig.rfind(')')].strip()
    parameters = []

    if param_list_str and param_list_str != 'void':  # 'void' means no parameters
        # Split parameters (handle commas not inside templates/brackets)
        param_decls = split_cpp_parameters(param_list_str)
        for decl in param_decls:
            decl = decl.strip()
            if not decl:
                continue
            # Try to split type and name from right to left
            param_info = parse_parameter_declaration(decl)
            if param_info:
                parameters.append(param_info)

    return {
        'return_type': return_type,
        'parameters': parameters,
        'num_parameters': len(parameters)
    }


def split_cpp_parameters(param_str: str):
    """
    Split a C++ parameter list string by top-level commas,
    e.g., 'int a, std::vector<float> b' → ['int a', 'std::vector<float> b']
    """
    if not param_str.strip() or param_str == 'void':
        return []
    params = []
    current = []
    tracker = BracketTracker()

    for ch in param_str:
        if ch in '()[]{}<>':
            tracker.update(ch)
        if ch == ',' and tracker.is_top_level():
            param = ''.join(current).strip()
            if param:  # Only add non-empty parameters
                params.append(param)
            current = []
        else:
            current.append(ch)

    if current:
        final_param = ''.join(current).strip()
        if final_param:  # Only add non-empty parameters
            params.append(final_param)
    return params


def parse_parameter_declaration(decl: str):
    """
    Parse a single parameter declaration, e.g. 'const std::string& name' into
    {'type': 'const std::string&', 'name': 'name'}; handles template types.
    Improved version that better handles template types.
    """
    decl = decl.strip()
    if not decl:
        return None

    # Remove possible default value (starting from top-level '=')
    tracker = BracketTracker()
    eq_pos = -1
    for i, ch in enumerate(decl):
        if ch in '()[]{}<>':
            tracker.update(ch)
        elif ch == '=' and tracker.is_top_level():
            eq_pos = i
            break

    if eq_pos != -1:
        decl = decl[:eq_pos].strip()

    # Now decl is 'type name' or just 'type'
    # Instead of simple splitting, we'll use a more robust approach
    # to find the parameter name

    # First, let's handle the case where there's no explicit parameter name
    # (this sometimes happens in function declarations)
    if not re.search(r'[a-zA-Z_][a-zA-Z0-9_]*$', decl):
        # No parameter name found, just return the type
        return {
            'type': decl,
            'name': None
        }

    # Use bracket tracking to find where the type ends and name begins
    tracker = BracketTracker()
    name_start = -1

    # Scan from the end to find the start of the parameter name
    # We look for the first identifier that's outside all brackets
    i = len(decl) - 1
    while i >= 0:
        ch = decl[i]

        if ch in '()[]{}<>':
            tracker.update(ch)

        # If we're at top level and find an identifier character
        if tracker.is_top_level() and re.match(r'[a-zA-Z0-9_]', ch):
            # Track back to find the start of this identifier
            name_start = i
            while name_start > 0 and re.match(r'[a-zA-Z0-9_]', decl[name_start - 1]):
                name_start -= 1

            # Check if this might be part of a type keyword (like 'int', 'bool', etc.)
            potential_name = decl[name_start:i+1]
            type_keywords = {'int', 'long', 'short', 'char', 'bool', 'float', 'double',
                             'void', 'auto', 'const', 'static', 'volatile', 'mutable',
                             'unsigned', 'signed'}

            # If it's not a type keyword and looks like a parameter name, use it
            if (potential_name not in type_keywords and
                    re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', potential_name)):
                break

        i -= 1

    if name_start != -1 and i >= 0:
        param_name = decl[name_start:i+1]
        param_type = decl[:name_start].strip()

        # Clean up the type - remove trailing &, * and whitespace
        param_type = param_type.rstrip('&* \t')

        return {
            'type': param_type,
            'name': param_name
        }

    # Fallback: if we can't find a clear parameter name, just return the type
    return {
        'type': decl,
        'name': None
    }
