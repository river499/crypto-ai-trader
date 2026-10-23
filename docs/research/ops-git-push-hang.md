# 运维排障笔记：git push 静默挂起（2026-10-23）

> 记录目的：这次排查花了约 1.5 小时，且**症状极具误导性**（看起来像网络问题）。
> 下次遇到同样症状可直接照下面走。

## 症状

- `git push` / `git fetch` / `git ls-remote` / `git credential fill` **全部静默挂起**
  （无任何输出、不报错、直到超时）
- 直连 HTTPS 正常：`Invoke-WebRequest https://github.com` ⇒ 200，580KB
- TCP 443 可连（`Test-NetConnection` ⇒ True）

⇒ **看起来像网络问题，实际不是。**

## 排查步骤（按顺序）

### 1. 先排除网络

```powershell
Invoke-WebRequest -Uri "https://github.com" -TimeoutSec 8 -UseBasicParsing   # 200 ⇒ 网络通
Test-NetConnection github.com -Port 443 -InformationLevel Quiet              # True
```

两项都正常 ⇒ **不是网络**，别再折腾代理/隧道。

### 2. 开 git trace 看它卡在哪一步

```powershell
$env:GIT_TRACE="$PWD\.optim\_trace.log"
$env:GIT_TRACE_CURL="$PWD\.optim\_curl.log"
git ls-remote origin        # 用 Start-Process 重定向到文件，否则看不到
```

关键证据（curl trace 末尾）：

```
<= Recv data: Repository not found.      ← GitHub 已回应，但认证失败
run_command: 'git credential-manager get'  ← git 转去找凭据
```

⇒ **GitHub 明确说"仓库不存在"= 没认证成功**，
git 于是去调 `git credential-manager get` 取凭据。

### 3. 检查凭据助手

```powershell
git config --list --show-origin | Select-String "credential"
```

本机 `.git/config` 里有：

```
credential.https://github.com.helper=!gh auth git-credential
```

而全局是 `credential.helper=manager`（**Windows 凭据管理器 GUI**）。

### 4. 确认是 credential-manager 卡住

```powershell
Get-Process | Where-Object { $_.ProcessName -match "git|credential" }
```

会看到 `git-credential-manager` 进程**一直挂着**（它在等一个弹窗，
而这个环境里弹不出来 ⇒ 永远等下去 ⇒ git 操作全部挂起）。

**杀掉它没用** —— 下次 git 再调它，它又卡住（本机实测：
杀掉后 `git credential fill` 仍超时）。⇒ 这不是"僵留进程"，
是**该 credential-manager 在无交互桌面下不可用**。

## 修复（已验证有效）

绕开所有凭据助手，直接用 token：

```powershell
# 1) 取 token（gh CLI 有自己的存储，不走 credential-manager）
$tok = (gh auth token).Trim()          # 或 .optim/gh_token.py（已封装）
# 2) 校验（不打印明文）
Invoke-RestMethod "https://api.github.com/user" -Headers @{ "Authorization"="Bearer $tok"; "User-Agent"="ps" }
# 3) 推（关键：credential.helper= 空 + core.askpass= 空 ⇒ 不触发任何助手）
$b64 = [Convert]::ToBase64String([Text.Encoding]::ASCII.GetBytes("river499:$tok"))
git -c credential.helper= -c core.askpass= -c http.version=HTTP/1.1 `
    -c "http.https://github.com/.extraheader=AUTHORIZATION: basic $b64" push origin main
```

结果：`6511223..71bfb71  main -> main` ✅

## 复用脚本

`.optim/gh_token.py` —— 取 token + API 校验 + 写到 `.optim/.gh_token`
（`.optim/` 已 gitignored，**不会**把 token 提交进仓库）。

## 附带发现

- `gh` CLI 本身可用（`gh auth token` 正常返回 40 字符 token，API 校验通过，
  登录用户 `river499`）⇒ **首选 gh 取 token**，不要用 `git credential fill`。
- 之前 bash 里的报错 `CRYPT_E_NO_REVOCATION_CHECK` 是**另一个**问题
  （git 用 schannel 时吊销检查失败），与本次挂起无关，但也会让 push 失败。
  本机 `~/.gitconfig` 已有 `http.schannelCheckRevoke=false` 兜底。
