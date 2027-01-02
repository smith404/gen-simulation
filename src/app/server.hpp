// =============================================================================
// server.hpp — Small HTTP server for the gensim web page (POSIX only).
//
// Listens on 127.0.0.1 only, so other computers cannot connect.  Other web
// sites open in the same browser are kept out by checking the Host and Origin
// headers and by requiring a JSON content type.
// =============================================================================
#pragma once

#include "api.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#define GENSIM_HAS_SERVER 1
#include <arpa/inet.h>
#include <csignal>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace gensim::app {

#ifdef GENSIM_HAS_SERVER

class Server {
public:
    /// port 0 picks a free one.  Throws std::runtime_error if it is in use.
    /// `runs`: the folder where the results of runs are kept, or empty for in
    /// memory only.
    Server(std::uint16_t port, std::filesystem::path page, std::filesystem::path runs = {})
        : page_{std::move(page)}, api_{std::move(runs)} {
        std::signal(SIGPIPE, SIG_IGN);
        listener_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listener_ < 0) fail("Cannot create a socket");
        const int yes = 1;
        ::setsockopt(listener_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
        sockaddr_in addr{};
        addr.sin_family      = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port        = htons(port);
        socklen_t len = sizeof addr;
        if (::bind(listener_, reinterpret_cast<sockaddr*>(&addr), sizeof addr) < 0 ||
            ::listen(listener_, 16) < 0 ||
            ::getsockname(listener_, reinterpret_cast<sockaddr*>(&addr), &len) < 0)
            fail("Cannot listen on port " + std::to_string(port));
        port_ = ntohs(addr.sin_port);
        prepare(listener_);
    }
    ~Server() {
        for (auto& c : clients_) ::close(c.fd);
        if (listener_ >= 0) ::close(listener_);
    }
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    [[nodiscard]] std::uint16_t port() const { return port_; }

    /// Handle whatever arrives within `timeout_ms` (-1: wait for something).
    void poll_once(int timeout_ms) {
        std::vector<pollfd> fds{{listener_, POLLIN, 0}};
        for (const auto& c : clients_)
            fds.push_back({c.fd, static_cast<short>(c.out.empty() ? POLLIN : POLLOUT), 0});
        if (::poll(fds.data(), static_cast<nfds_t>(fds.size()), timeout_ms) <= 0) return;

        for (std::size_t k = 0; k < clients_.size(); ++k)
            if (fds[k + 1].revents && !serve(clients_[k])) {
                ::close(clients_[k].fd);
                clients_[k].fd = -1;
            }
        std::erase_if(clients_, [](const Client& c) { return c.fd < 0; });

        if (fds[0].revents & POLLIN) {
            const int fd = ::accept(listener_, nullptr, nullptr);
            if (fd >= 0) {
                prepare(fd);
                if (clients_.size() >= kMaxClients) {        // drop the longest idle
                    ::close(clients_.front().fd);
                    clients_.erase(clients_.begin());
                }
                clients_.push_back({fd, {}, {}});
            }
        }
    }

    /// Serve until the program is asked to end (Ctrl+C), so that the runs can
    /// be saved as they are.
    void run() {
        static volatile std::sig_atomic_t asked_to_end;
        asked_to_end = 0;
        for (const int signal : {SIGINT, SIGTERM}) std::signal(signal, [](int) { asked_to_end = 1; });
        while (!asked_to_end) poll_once(500);
        for (const int signal : {SIGINT, SIGTERM}) std::signal(signal, SIG_DFL);
    }

private:
    static constexpr std::size_t kMaxClients = 64;
    static constexpr std::size_t kMaxRequest = 1 << 20;

    struct Client { int fd; std::string in, out; };

    [[noreturn]] void fail(const std::string& what) {
        const std::string reason = std::strerror(errno);
        if (listener_ >= 0) ::close(listener_);
        throw std::runtime_error(what + ": " + reason);
    }

    static void prepare(int fd) {
        ::fcntl(fd, F_SETFL, O_NONBLOCK);
        ::fcntl(fd, F_SETFD, FD_CLOEXEC);
    }

    /// Returns false when the connection is finished.
    bool serve(Client& c) {
        if (c.out.empty()) {
            char buf[16384];
            const auto n = ::recv(c.fd, buf, sizeof buf, 0);
            if (n < 0) return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR;
            if (n == 0) return false;
            c.in.append(buf, static_cast<std::size_t>(n));
            const auto response = respond(c.in);
            if (!response) return true;                      // request not complete yet
            c.out = format(*response);
        }
        const auto n = ::send(c.fd, c.out.data(), c.out.size(), 0);
        if (n < 0) return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR;
        c.out.erase(0, static_cast<std::size_t>(n));
        return !c.out.empty();                               // one request per connection
    }

    static std::string format(const Response& r) {
        const char* text = r.status == 200 ? "OK" : "Error";
        return "HTTP/1.1 " + std::to_string(r.status) + " " + text +
               "\r\nContent-Type: " + r.type +
               "\r\nContent-Length: " + std::to_string(r.body.size()) +
               (r.filename.empty() ? "" : "\r\nContent-Disposition: attachment; filename=\"" + r.filename + "\"") +
               "\r\nCache-Control: no-store"
               "\r\nX-Content-Type-Options: nosniff"
               "\r\nX-Frame-Options: DENY"
               "\r\nConnection: close\r\n\r\n" + r.body;
    }

    std::optional<Response> respond(const std::string& in) {
        auto plain = [](int status, std::string body) { return Response{status, "text/plain", std::move(body)}; };
        if (in.size() > kMaxRequest) return plain(413, "Request too large");
        const auto end = in.find("\r\n\r\n");
        if (end == std::string::npos) return std::nullopt;

        // Request line and headers
        const auto line_end = in.find("\r\n");
        const auto s1 = in.find(' '), s2 = in.find(' ', s1 + 1);
        if (s1 >= line_end || s2 >= line_end) return plain(400, "Bad request");
        const std::string method = in.substr(0, s1);
        std::string path = in.substr(s1 + 1, s2 - s1 - 1);
        path = path.substr(0, path.find('?'));
        std::map<std::string, std::string> headers;
        for (auto pos = line_end + 2; pos < end;) {
            const auto stop = std::min(in.find("\r\n", pos), end), colon = in.find(':', pos);
            if (colon >= stop) return plain(400, "Bad request");
            std::string name = in.substr(pos, colon - pos), value = in.substr(colon + 1, stop - colon - 1);
            for (char& ch : name) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            value.erase(0, value.find_first_not_of(" \t"));
            value.erase(value.find_last_not_of(" \t") + 1);
            headers[name] = value;
            pos = stop + 2;
        }

        // Reaching us under another name means that a web site has pointed its
        // own address at this computer.
        const std::string host = headers["host"], p = ":" + std::to_string(port_);
        if (host != "127.0.0.1" + p && host != "localhost" + p) return plain(403, "Unknown host");

        if (method == "GET") {
            if (path != "/") return plain(404, "Not found");
            std::ifstream file(page_, std::ios::binary);
            if (!file) return plain(500, "Cannot read " + page_.string());
            return Response{200, "text/html; charset=utf-8",
                            {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()}};
        }
        if (method != "POST") return plain(405, "Method not allowed");
        if (headers.count("origin") && headers["origin"] != "http://" + host)
            return plain(403, "Requests from other sites are not allowed");
        if (headers["content-type"].rfind("application/json", 0) != 0)
            return plain(415, "Expected application/json");

        const std::string& length = headers["content-length"];
        if (length.empty() || length.size() > 9 ||
            !std::all_of(length.begin(), length.end(), [](unsigned char ch) { return std::isdigit(ch); }))
            return plain(411, "Content-Length required");
        const std::size_t size = std::stoul(length);
        if (size > kMaxRequest) return plain(413, "Request too large");
        if (in.size() - (end + 4) < size) return std::nullopt;
        return api_.handle(path, in.substr(end + 4, size));
    }

    std::filesystem::path page_;
    int listener_ = -1;
    std::uint16_t port_ = 0;
    std::vector<Client> clients_;
    Api api_;
};

#endif  // GENSIM_HAS_SERVER

}  // namespace gensim::app
