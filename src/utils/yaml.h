#pragma once
// 极简 YAML 配置:支持两级嵌套 map + list of map + 标量。
// 只为 pipeline 配置服务,不追求 YAML 完备性。
// 语法子集:
//   key: value
//   key:
//     sub: value
//   - name: x        # list item
//     priority: 0
//   # 注释
//   key: [a, b, c]   # 内联数组
//   key: {a: 1, b: 2}
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace mini {

struct Node;
using NodePtr = std::shared_ptr<Node>;

struct Node {
  std::string scalar;
  std::map<std::string, NodePtr> map;
  std::vector<NodePtr> list;
  bool is_map() const { return !map.empty(); }
  bool is_list() const { return !list.empty(); }
  bool is_scalar() const { return map.empty() && list.empty(); }

  NodePtr get(const std::string& k) const {
    auto it = map.find(k);
    return it == map.end() ? nullptr : it->second;
  }
  std::string str(const std::string& k, const std::string& def = "") const {
    auto n = get(k);
    return n ? n->scalar : def;
  }
  int int_(const std::string& k, int def = 0) const {
    auto n = get(k);
    if (!n || n->scalar.empty()) return def;
    return std::atoi(n->scalar.c_str());
  }
  float float_(const std::string& k, float def = 0.f) const {
    auto n = get(k);
    if (!n || n->scalar.empty()) return def;
    return (float)std::atof(n->scalar.c_str());
  }
  bool bool_(const std::string& k, bool def = false) const {
    auto n = get(k);
    if (!n) return def;
    return n->scalar == "true" || n->scalar == "1" || n->scalar == "yes";
  }
};

NodePtr parse_file(const std::string& path, std::string* err);
NodePtr parse_string(const std::string& text, std::string* err);

}  // namespace mini
