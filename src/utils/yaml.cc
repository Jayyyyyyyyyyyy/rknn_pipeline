#include "yaml.h"

#include <cctype>
#include <fstream>
#include <sstream>

namespace mini {

// 解析状态:用缩进栈。只为两级/三级配置服务。
struct Parser {
  std::vector<std::pair<int, NodePtr>> stack;  // (indent, node)
  NodePtr root = std::make_shared<Node>();
  std::vector<NodePtr> last_list_item;  // 每层最近的 list item,同缩进 key 挂进去

  NodePtr cur(int indent) {
    while (stack.size() > 1 && indent < stack.back().first) stack.pop_back();
    return stack.back().second;
  }

  void push(int indent, NodePtr n) { stack.emplace_back(indent, n); }

  NodePtr ensure_map(NodePtr parent) {
    if (parent->map.empty() && parent->scalar.empty() && parent->list.empty()) return parent;
    // 已经是 map 就用
    return parent;
  }

  NodePtr new_child(NodePtr parent, const std::string& key) {
    auto child = std::make_shared<Node>();
    parent->map[key] = child;
    return child;
  }
};

static std::string trim(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && isspace((unsigned char)s[a])) ++a;
  while (b > a && isspace((unsigned char)s[b - 1])) --b;
  return s.substr(a, b - a);
}

static std::string strip_quotes(const std::string& s) {
  if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\'')))
    return s.substr(1, s.size() - 2);
  return s;
}

// 解析 [a, b, c] 或 {k: v, k2: v2}
static void parse_inline(const std::string& text, NodePtr node) {
  if (text.empty()) return;
  if (text.front() == '[') {
    std::string body = text.substr(1, text.find(']') - 1);
    std::stringstream ss(body);
    std::string item;
    while (std::getline(ss, item, ',')) {
      auto n = std::make_shared<Node>();
      n->scalar = strip_quotes(trim(item));
      node->list.push_back(n);
    }
    return;
  }
  if (text.front() == '{') {
    std::string body = text.substr(1, text.rfind('}') - 1);
    std::stringstream ss(body);
    std::string item;
    while (std::getline(ss, item, ',')) {
      auto p = item.find(':');
      if (p == std::string::npos) continue;
      auto n = std::make_shared<Node>();
      n->scalar = strip_quotes(trim(item.substr(p + 1)));
      node->map[trim(item.substr(0, p))] = n;
    }
    return;
  }
  node->scalar = strip_quotes(text);
}

NodePtr parse_string(const std::string& text, std::string* err) {
  auto root = std::make_shared<Node>();
  struct Frame {
    int indent;
    NodePtr node;
    NodePtr last_item;  // 该缩进下最近的 list item
  };
  std::vector<Frame> stk;
  stk.push_back({-1, root, nullptr});

  std::istringstream ss(text);
  std::string line;
  int lineno = 0;
  while (std::getline(ss, line)) {
    ++lineno;
    // 去注释(不在引号里的 #)
    for (size_t i = 0; i < line.size(); ++i) {
      if (line[i] == '#' && (i == 0 || line[i - 1] != '\\')) {
        // 粗略:前面是空格或行首才算注释
        if (i == 0 || isspace((unsigned char)line[i - 1])) {
          line = line.substr(0, i);
          break;
        }
      }
    }
    if (trim(line).empty()) continue;
    int indent = 0;
    while (indent < (int)line.size() && line[indent] == ' ') ++indent;
    std::string body = trim(line);
    if (body.empty()) continue;

    while (stk.size() > 1 && indent <= stk.back().indent) stk.pop_back();
    NodePtr parent = stk.back().node;
    NodePtr last_item = stk.back().last_item;

    if (body[0] == '-') {
      // list item: - key: value 或 - value
      std::string rest = trim(body.substr(1));
      auto item = std::make_shared<Node>();
      if (rest.empty()) {
        parent->list.push_back(item);
        stk.push_back({indent, item, item});
        continue;
      }
      auto colon = rest.find(':');
      if (colon == std::string::npos) {
        item->scalar = strip_quotes(rest);
        parent->list.push_back(item);
        continue;
      }
      // 第一个 kv 挂在 item 上,后续同缩进 key 也挂这个 item
      std::string k = trim(rest.substr(0, colon));
      std::string v = trim(rest.substr(colon + 1));
      if (v.empty()) {
        auto child = std::make_shared<Node>();
        item->map[k] = child;
        parent->list.push_back(item);
        stk.push_back({indent, item, item});
        // 还要能继续挂 key
        stk.back().last_item = item;
        continue;
      }
      auto child = std::make_shared<Node>();
      parse_inline(v, child);
      item->map[k] = child;
      parent->list.push_back(item);
      stk.back().last_item = item;
      continue;
    }

    auto colon = body.find(':');
    if (colon == std::string::npos) {
      if (err) *err = "line " + std::to_string(lineno) + ": 没有 ':' : " + body;
      return nullptr;
    }
    std::string k = trim(body.substr(0, colon));
    std::string v = trim(body.substr(colon + 1));
    if (v.empty()) {
      auto child = std::make_shared<Node>();
      if (last_item && indent > stk.back().indent - 2 && parent != root && false) {
      }
      // 如果 parent 是 list item(没有 scalar),挂到 parent;否则挂 parent.map
      parent->map[k] = child;
      stk.push_back({indent, child, nullptr});
      continue;
    }
    auto child = std::make_shared<Node>();
    parse_inline(v, child);
    // 同缩进的连续 key:如果上个 frame 是 list item 且 indent 相同,挂到 last_item
    if (!parent->list.empty() && stk.back().last_item) {
      // 已 pop 到 parent;如果 parent 是 list 容器,新 key 应挂最近 item
      if (parent->is_list() && stk.size() > 1) {
        stk.back().last_item->map[k] = child;
        continue;
      }
    }
    parent->map[k] = child;
  }
  return root;
}

NodePtr parse_file(const std::string& path, std::string* err) {
  std::ifstream f(path);
  if (!f) {
    if (err) *err = "无法打开 " + path;
    return nullptr;
  }
  std::stringstream ss;
  ss << f.rdbuf();
  return parse_string(ss.str(), err);
}

}  // namespace mini
