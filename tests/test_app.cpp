// =============================================================================
// test_app.cpp — Checks on the app behind `gensim serve` and `gensim run`.
// Exits non-zero on failure.
//
//   g++ -O2 -std=c++20 -Iinclude -pthread -o test_app tests/test_app.cpp
//   ./test_app
// =============================================================================
#include "../src/app/cli.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace gensim;
using namespace gensim::app;

static int g_checks = 0, g_failures = 0;

static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_failures; std::printf("FAIL: %s\n", what.c_str()); }
}
static void near(double value, double expected, double tolerance, const std::string& what) {
    check(std::abs(value - expected) <= tolerance,
          what + ": " + std::to_string(value) + ", expected " + std::to_string(expected));
}
static bool rejects(const std::string& json) {
    try { Engine e(Json::parse(json)); } catch (const std::invalid_argument&) { return true; }
    return false;
}
static double mean(const Json& list) {
    double sum = 0;
    std::size_t n = 0;
    for (const auto& x : list.array("list")) if (!x.is_null()) { sum += x.number("x"); ++n; }
    return sum / double(n);
}
static Json event(const std::string& json) { return Json::parse(json); }

// ── Genotype files ──────────────────────────────────────────────────────────
static void test_genotypes() {
    namespace fs = std::filesystem;
    auto slurp = [](const fs::path& p) {
        std::ifstream in(p);
        return std::string{std::istreambuf_iterator<char>(in), {}};
    };
    const fs::path dir = fs::temp_directory_path() / "gensim_test_genotypes";
    fs::create_directories(dir);
    Engine e(Json::parse(R"({"settings":{"N":20,"sites":50,"replicates":2,"demes":2,"init_sites":10,"mating":"sexual"},
        "events":[{"gen":3,"type":"sweep","s":0.5,"h":0.25,"copies":10,"site":26}]})"));
    e.advance(5, 5);

    const std::string text = e.export_genotypes("vcf", "a", 1).at(0).bytes;
    check(text.find("\tpop1_ind9\tpop2_ind10\t") != std::string::npos, "VCF: samples are named by deme");
    check(text.find("LABEL=tracked;S=0.5;DOM=0.25") != std::string::npos, "VCF: the introduced mutation");
    std::size_t sites = 0;
    for (std::size_t s = 0; s < 50; ++s) {
        bool any = false;
        for (std::size_t h = 0; h < 40; ++h) any = any || e.genotypes(1).get(h, s) != kRefAllele;
        sites += any;
    }
    std::istringstream lines(text);
    std::size_t records = 0;
    for (std::string line; std::getline(lines, line);) records += line[0] != '#';
    check(records == sites,
          "VCF: one line per site");

    for (const char* name : {"a.vcf", "a.ms", "a.ped", "a.geno"}) e.save_genotypes(dir / name, 1);
    check(slurp(dir / "a.vcf") == text, "VCF file");
    check(slurp(dir / "a.ms").rfind("gensim 40 1\n", 0) == 0, "ms file");
    check(slurp(dir / "a.ped").find("Pop2 ind11 0 0 1 ") != std::string::npos && fs::exists(dir / "a.map"), "PLINK files");
    check(slurp(dir / "a.ind").find("ind11\tM\tPop2") != std::string::npos && fs::exists(dir / "a.snp"), "EIGENSTRAT files");
    auto fails = [](auto f) { try { f(); } catch (const std::exception&) { return true; } return false; };
    // A sample: the same number from both demes, with their own genotypes
    const auto sample = e.export_genotypes("plink", "x", 1, 6);
    check(sample.size() == 2 && sample[0].name == "x.ped" && sample[1].name == "x.map", "names of exported files");
    std::istringstream ped(sample[0].bytes);
    const std::string full = slurp(dir / "a.ped");
    std::size_t people = 0, second = 0;
    for (std::string line; std::getline(ped, line); ++people) {
        second += line.find("Pop2") != line.npos;
        std::size_t at = 0;                          // genotypes start at the 7th column
        for (int k = 0; k < 6; ++k) at = line.find(' ', at) + 1;
        check(full.find(line.substr(at)) != full.npos, "sampled genotypes are those of an individual");
    }
    check(people == 6 && second == 3, "sample: equal numbers from every deme");
    check(e.export_genotypes("plink", "x", 1, 6)[0].bytes == sample[0].bytes, "sample: always the same");
    check(e.export_genotypes("vcf", "x", 1, 1000)[0].bytes == text, "sample larger than the population");

    // Genealogies are recorded by running again, and give the same genotypes
    check(!e.records_trees(), "genealogy not recorded");
    const auto again = e.replay_with_trees();
    check(again->records_trees() && again->generation() == e.generation() &&
          again->export_genotypes("vcf", "a", 1)[0].bytes == text, "replay with genealogy");
    check(again->export_genotypes("trees", "a", 1, 4)[0].bytes.size() > 100, "sampled genealogy");
    check(fails([&] { (void)e.export_genotypes("trees", "a", 1); }), "genealogy that was not recorded");

    check(crc32("123456789") == 0xCBF43926U, "CRC-32");
    check(fails([&] { e.save_genotypes(dir / "a.txt", 0); }), "unknown format");
    check(fails([&] { e.save_genotypes(dir / "none" / "a.vcf", 0); }), "unwritable file");
    check(fails([&] { e.save_genotypes(dir / "a.vcf", 2); }), "no such replicate");

    // The command line, one file per replicate.
    std::ofstream(dir / "s.json") << R"({"settings":{"N":20,"sites":50,"replicates":2,"init_sites":10}})";
    std::ostringstream csv;
    auto* out = std::cout.rdbuf(csv.rdbuf());
    std::vector<std::string> args = {"gensim", "run", (dir / "s.json").string(), "--generations", "5",
                                     "--genotypes", (dir / "b.vcf").string()};
    std::vector<char*> argv;
    for (auto& a : args) argv.push_back(a.data());
    const int status = command_line(int(argv.size()), argv.data());
    std::cout.rdbuf(out);
    check(status == 0 && slurp(dir / "b-1.vcf").rfind("##fileformat", 0) == 0 &&
          fs::exists(dir / "b-2.vcf") && !fs::exists(dir / "b.vcf"), "gensim run --genotypes");
    fs::remove_all(dir);
}

// ── Comparing settings on the command line ──────────────────────────────────
struct Output { int status; std::string out, err; };
static Output command(std::vector<std::string> args) {
    args.insert(args.begin(), "gensim");
    std::vector<char*> argv;
    for (auto& a : args) argv.push_back(a.data());
    std::ostringstream out, err;
    auto *o = std::cout.rdbuf(out.rdbuf()), *e = std::cerr.rdbuf(err.rdbuf());
    const int status = command_line(int(argv.size()), argv.data());
    std::cout.rdbuf(o);
    std::cerr.rdbuf(e);
    return {status, out.str(), err.str()};
}

static void test_variations() {
    const auto path = (std::filesystem::temp_directory_path() / "gensim_test_variations.json").string();
    auto setup = [&](const std::string& json) { std::ofstream(path) << json; };
    setup(R"({"settings":{"N":20,"sites":50,"replicates":2,"init_sites":10},"generations":4,"every":2,
              "events":[{"gen":1,"type":"bottleneck","size":8,"duration":1}]})");

    const auto all = command({"run", path, "--set", "N=10,30", "--set", "mating=random,selfing"});
    check(all.status == 0 && all.out.rfind("N,mating,generation,", 0) == 0, "variations: header");
    check(std::count(all.out.begin(), all.out.end(), '\n') == 1 + 4 * 3 * 2, "variations: rows");
    check(all.err.find("[4/4] N=30, mating=selfing") != std::string::npos, "variations: progress");

    // Each combination gives the same as running it alone.
    auto rows = [](const std::string& csv, const std::string& prefix) {
        std::string out;
        std::istringstream is(csv);
        for (std::string line; std::getline(is, line);)
            if (line.rfind(prefix, 0) == 0 && line.find("gen") == line.npos) out += line.substr(prefix.size()) + "\n";
        return out;
    };
    setup(R"({"settings":{"N":30,"mating":"selfing","sites":50,"replicates":2,"init_sites":10},"generations":4,"every":2,
              "events":[{"gen":1,"type":"bottleneck","size":8,"duration":1}]})");
    const auto alone = command({"run", path});
    check(!rows(alone.out, "").empty() && rows(all.out, "30,selfing,") == rows(alone.out, ""), "variations: same as alone");
    check(command({"run", path, "--set", "N=40"}).out.find("\n40,0,1,40,") != std::string::npos, "one value");
    check(command({"run", path, "--set", "mu=1e-3,0"}).out.find("\n0.001,0,1,") != std::string::npos, "small numbers");

    auto fails = [&](std::vector<std::string> args, const std::string& why) {
        args.insert(args.begin(), {"run", path});
        const auto r = command(args);
        check(r.status == 1 && r.out.empty() && r.err.find(why) != std::string::npos, "rejected: " + why + "\n" + r.err);
    };
    fails({"--set", "N=10,1"}, "(with N=1)");
    fails({"--set", "demes=1,5"}, "(with demes=5)");              // the bottleneck is too small
    fails({"--set", "size=3"}, "Unknown setting: size");
    fails({"--set", "N=10", "--set", "N=20"}, "given twice");
    for (const char* bad : {"N", "N=", "N=1,", "N=,1", "=3"}) fails({"--set", bad}, "NAME=VALUE");
    fails({"--set", "N=10,20", "--genotypes", "x.vcf"}, "single combination");
    std::filesystem::remove(path);
}

// ── Chromosomes ─────────────────────────────────────────────────────────────
static void test_chromosomes() {
    // Chance that two sites are inherited from different copies.
    LiveRecombination rec{{2.0}, 3};                         // chromosomes of 33, 33 and 34 sites
    std::mt19937_64 rng(5);
    const int R = 40000;
    std::map<std::pair<std::size_t, std::size_t>, int> n{{{32, 33}, 0}, {{10, 90}, 0}, {{65, 66}, 0}, {{31, 32}, 0}, {{34, 64}, 0}};
    bool valid = true;
    for (int k = 0; k < R; ++k) {
        const auto bps = rec.breakpoints(100, rng);
        valid = valid && std::is_sorted(bps.begin(), bps.end()) && std::adjacent_find(bps.begin(), bps.end()) == bps.end();
        for (auto& [pair, count] : n)
            count += std::count_if(bps.begin(), bps.end(), [&, p = pair](auto b) { return b > p.first && b <= p.second; }) % 2;
    }
    check(valid, "breakpoints are sorted and unique");
    auto like = [&](int k, double p) { return std::abs(k - R * p) < 5 * std::sqrt(R * p * (1 - p)); };
    check(like(n[{32, 33}], 0.5) && like(n[{65, 66}], 0.5) && like(n[{10, 90}], 0.5), "chromosomes are independent");
    check(like(n[{31, 32}], 1 - std::exp(-2.0 / 99)), "crossovers between neighbours");
    check(like(n[{34, 64}], (1 - std::pow(2 * std::exp(-2.0 / 99) - 1, 30)) / 2), "crossovers within a chromosome");

    Engine e(Json::parse(R"({"settings":{"sites":100,"chromosomes":3,"init_sites":100,"mu":0,"N":50,"replicates":1}})"));
    (void)e.advance(3, 3);
    const Json ld = e.ld_decay();
    bool within = !ld.array("ld").empty();
    for (const Json& p : ld.array("ld")) within = within && p.array("bin")[0].number("distance") <= 34;
    check(within, "LD is shown within chromosomes");
    const std::string vcf = e.export_genotypes("vcf", "a", 0)[0].bytes;
    check(vcf.find("##contig=<ID=3,length=34>") != std::string::npos &&
          vcf.find("\n2\t1\t") != std::string::npos, "chromosomes in the VCF file");
    check(rejects(R"({"settings":{"sites":5,"chromosomes":6}})"), "more chromosomes than sites");

    // Recording genealogies changes nothing; without it there are none to save.
    const Json setup = Json::parse(R"({"settings":{"sites":100,"chromosomes":3,"demes":2,"mu":1e-3,"N":40,"replicates":2}})");
    Engine plain(setup), recorded(setup, true);
    check(Json(plain.advance(60, 20)).dump() == Json(recorded.advance(60, 20)).dump(), "recording changes nothing");
    const auto file = std::filesystem::temp_directory_path() / "gensim_test_app.trees";
    recorded.save_genotypes(file, 1);
    check(std::filesystem::file_size(file) > 5000, "a .trees file");
    std::filesystem::remove(file);
    bool refused = false;
    try { plain.save_genotypes(file, 1); } catch (const std::logic_error&) { refused = true; }
    check(refused && !std::filesystem::exists(file), "no genealogy to save");
}

// ── Selection on a trait ────────────────────────────────────────────────────
static void test_trait() {
    const std::string settings = R"({"settings":{"fitness":"trait","N":300,"sites":200,"replicates":4,"init_sites":40,
        "effect_sd":0.5,"width":3,"crossovers":10},"events":[{"gen":10,"type":"set","values":{"optimum":5}}]})";
    Engine e(Json::parse(settings));
    const Json start = e.sample();
    near(mean(start["trait_mean"]), 0, 1e-9, "trait at the start");
    const auto before = e.advance(10, 10), after = e.advance(150, 150);
    near(mean(before[0]["trait_mean"]), 0, 0.7, "trait at the first optimum");
    near(mean(after.back()["trait_mean"]), 5, 0.7, "trait at the new optimum");
    near(after.back()["optimum"].number("optimum"), 5, 0, "optimum in the sample");
    check(mean(after.back()["w"]) > 0.85 && mean(after.back()["trait_var"]) > 0, "fitness recovers");

    Engine again(Json::parse(settings));                   // other samples, same results
    (void)again.advance(160, 7);
    check(again.sample()["trait_mean"].dump() == e.sample()["trait_mean"].dump(), "trait runs repeat exactly");

    auto refuses = [](Engine& x, const std::string& change) {
        try { x.apply(Json::parse(change)); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    check(refuses(e, R"({"type":"set","values":{"fitness":"additive"}})"), "no change from a trait while running");
    Engine other(Json::parse("{}"));
    check(refuses(other, R"({"type":"set","values":{"fitness":"trait"}})"), "no change to a trait while running");
    check(!refuses(other, R"({"type":"set","values":{"fitness":"additive"}})"), "other changes are fine");
    check(other.sample()["trait_mean"].is_null(), "no trait otherwise");
    check(rejects(R"({"settings":{"width":0}})"), "width must be positive");
}

// ── JSON ────────────────────────────────────────────────────────────────────
static void test_json() {
    const std::string text = R"({"a":[1,-2.5,1e-05,0.1,true,false,null],"b":{"c":"x\"\\é"},"d":[],"e":{}})";
    check(Json::parse(text).dump() == text, "JSON round trip: " + Json::parse(text).dump());
    check(Json::parse(R"(" \u00e9\n\/ ")").string("s") == " é\n/ ", "JSON escapes");
    check(Json::parse(Json(0.1 + 0.2).dump()).number("x") == 0.1 + 0.2, "JSON numbers are exact");
    for (const char* bad : {"", "{", "[1,]", "{\"a\"}", "1 2", "nul", "\"abc", "1e999", "--1", "\"\\u12\"", "{1:2}"}) {
        bool thrown = false;
        try { (void)Json::parse(bad); } catch (const std::invalid_argument&) { thrown = true; }
        check(thrown, std::string("invalid JSON accepted: ") + bad);
    }
    bool thrown = false;
    try { (void)Json::parse(std::string(100000, '[')); } catch (const std::invalid_argument&) { thrown = true; }
    check(thrown, "deeply nested JSON");
}

// ── Settings ────────────────────────────────────────────────────────────────
static void test_settings() {
    check(!rejects("{}"), "defaults");
    for (const char* s : {R"("N":1)", R"("N":10.5)", R"("N":"5")", R"("N":null)", R"("mu":-1)", R"("x":1)",
                          R"("mating":"other")", R"("demes":5,"N":9)", R"("sites":20000,"N":1000)",
                          R"("frac_deleterious":0.6,"frac_beneficial":0.6)", R"("init_sites":2000)",
                          R"("mu":0.01,"N":1000,"replicates":10)"})
        check(rejects(std::string("{\"settings\":{") + s + "}}"), std::string("invalid settings accepted: ") + s);
    for (const char* e : {R"({"type":"other"})", R"({"type":"sweep"})", R"({"type":"sweep","s":0.1,"site":1000})",
                          R"({"type":"bottleneck","size":1,"duration":5})", R"({"type":"growth","rate":0,"max":500})",
                          R"({"type":"growth","rate":0.1,"max":100})", R"({"type":"set","values":{"sites":5}})"}) {
        Engine engine(Json{});
        bool thrown = false;
        try { engine.apply(event(e)); } catch (const std::invalid_argument&) { thrown = true; }
        check(thrown && engine.state()["log"].array("log").empty(), std::string("invalid event accepted: ") + e);
    }
}

// ── Statistics agree with the library ───────────────────────────────────────
static void test_census() {
    for (const char* s : {R"("demes":1,"N":31,"mating":"selfing")", R"("demes":3,"N":31,"migration":0.05)"}) {
        Engine e(Json::parse(std::string("{\"settings\":{\"mu\":0.001,\"sites\":70,\"replicates\":2,\"init_sites\":9,") + s + "}}"));
        for (int round = 0; round < 5; ++round) {
            e.advance(17, 0);
            const Json sample = e.sample();
            for (std::size_t r = 0; r < 2; ++r) {
                const auto& g = e.genotypes(r);
                const auto summary = compute_summary_dense(g);
                const double pi = summary.pi / 70;           // the library sums over sites
                near(sample["pi"].array("pi")[r].number("pi"), pi, 1e-12, "census: pi");
                near(sample["seg"].array("seg")[r].number("seg"), double(summary.segregating_sites), 0, "census: variable sites");
                if (!sample["fst"].is_null()) {
                    // Individuals 0–10, 11–20 and 21–30
                    std::vector<std::vector<std::size_t>> demes(3);
                    for (std::size_t i = 0; i < 31; ++i) demes[i * 3 / 31].push_back(i);
                    double within = 0, between = 0;
                    for (std::size_t a = 0; a < 3; ++a)
                        for (std::size_t b = a + 1; b < 3; ++b)
                            for (SiteIndex site = 0; site < 70; ++site) {
                                const auto c = gensim::detail::hudson_components(g, site, demes[a], demes[b]);
                                within += c.within;
                                between += c.between;
                            }
                    near(sample["fst"].array("fst")[r].number("fst"), 1 - within / between, 1e-12, "census: Fst");
                }
                double het = 0;
                for (std::size_t i = 0; i < 31; ++i)
                    for (std::size_t site = 0; site < 70; ++site) het += g.get(2 * i, site) != g.get(2 * i + 1, site);
                near(sample["fis"].array("fis")[r].number("fis"), 1 - het / 31 / 70 / pi, 1e-12, "census: Fis");
            }
        }
    }
}

// ── Same settings and events, same results ──────────────────────────────────
static void test_repeatable() {
    const std::string settings = R"("settings":{"N":60,"sites":300,"replicates":4,"demes":2,"mu":0.0005,"frac_deleterious":0.5})";
    Engine live(Json::parse("{" + settings + "}"));
    live.advance(10, 1);
    live.apply(event(R"({"type":"sweep","s":0.2,"copies":5,"reintroduce":true})"));
    live.advance(25, 1, 1e-6);                           // one generation per call
    while (live.generation() < 30) live.advance(1, 1, 1);
    live.apply(event(R"({"type":"bottleneck","size":8,"duration":5})"));
    live.advance(20, 4);
    live.apply(event(R"({"type":"set","values":{"N":90,"mu":0.001,"mating":"sexual","fitness":"additive"}})"));
    live.advance(100 - live.generation(), 3, 1e9);

    // As saved by the page
    Json::Object saved = Json::parse("{" + settings + "}").object("saved");
    saved["events"] = live.state()["log"];
    Engine replay(Json::parse(Json(saved).dump()));
    replay.advance(100, 0);
    check(live.generation() == 100 && replay.generation() == 100, "generation count");
    check(replay.sample()["pi"].dump() == live.sample()["pi"].dump() && live.size() == 90, "replay: statistics");
    for (std::size_t r = 0; r < 4; ++r) {
        bool same = true;
        for (std::size_t h = 0; h < 180; ++h)
            for (std::size_t s = 0; s < 300; ++s) same = same && live.genotypes(r).get(h, s) == replay.genotypes(r).get(h, s);
        check(same, "replay: genotypes differ");
    }
}

// ── Large populations, on several threads ───────────────────────────────────
static void test_large() {
    check(rejects(R"({"settings":{"N":10000,"sites":2000,"replicates":1}})") &&
          rejects(R"({"settings":{"N":10000,"sites":20000,"replicates":1,"large":1}})") &&
          rejects(R"({"settings":{"N":100,"sites":100,"large":2}})"), "size limits");
    Engine big(Json::parse(R"({"settings":{"N":10000,"sites":2000,"replicates":1,"large":1,"mu":1e-6}})"));
    big.advance(2, 0);
    check(big.generation() == 2 && big.genotypes(0).num_individuals() == 10000, "a large population runs");
    check(rejects(R"({"settings":{"N":100,"sites":100},"events":[{"gen":1,"type":"set","values":{"large":1}}]})"),
          "large cannot change while running");

    // The same settings and events give the same results, and other ones than without.
    auto run = [](const char* large) {
        Engine e(Json::parse(std::string(R"({"settings":{"N":300,"sites":200,"replicates":3,"demes":2,"mu":0.0005,
            "frac_deleterious":0.5,"mating":"sexual","large":)") + large + R"(},
            "events":[{"gen":10,"type":"sweep","s":0.2,"copies":5,"reintroduce":true},
                      {"gen":20,"type":"bottleneck","size":40,"duration":5},{"gen":30,"type":"split","demes":4}]})"));
        std::string samples;
        for (const Json& s : e.advance(40, 5)) samples += Json(s["pi"]).dump() + Json(s["w"]).dump();
        return samples + Json(e.state()["sfs"]).dump();
    };
    const std::string large = run("1");
    check(large == run("1") && large != run("0") && run("0") == run("0"), "large runs are repeatable");
}

// ── Population size ─────────────────────────────────────────────────────────
static void test_sizes() {
    Engine e(Json::parse(R"({"settings":{"N":100,"sites":10,"replicates":1,"demes":2},
        "events":[{"gen":5,"type":"bottleneck","size":4,"duration":3},
                  {"gen":20,"type":"growth","rate":0.1,"max":200},
                  {"gen":40,"type":"set","values":{"N":100}}]})"));
    std::vector<double> n{100};
    for (const auto& s : e.advance(50, 1)) n.push_back(s["n"].number("n"));
    check(n[5] == 100 && n[6] == 4 && n[8] == 4 && n[9] == 100 && n[20] == 100, "bottleneck");
    check(n[24] > 110 && n[24] < 170 && n[30] == 200 && n[40] == 200, "growth stops at the maximum");
    check(n[41] == 100 && n[50] == 100, "size set back after growth");
    check(e.genotypes(0).num_individuals() == 100, "actual number of individuals");
}

// ── Planned events, splits, and the size over the whole run ─────────────────
static void test_plan() {
    const std::string settings = R"("settings":{"N":80,"sites":200,"replicates":2,"mu":0.0005,"migration":0})";
    auto refuses = [](Engine& e, auto&& change) {
        const std::string before = e.state(500).dump();
        try { change(); } catch (const std::invalid_argument&) { return e.state(500).dump() == before; }
        return false;
    };
    // The size in a generation, from [generation, size, subpopulations] where they change.
    auto at = [](const Json& points, double g, std::size_t column = 1) {
        double value = column == 1 ? 80 : 1;             // as at the start
        for (const Json& p : points.array("points"))
            if (p.array("point")[0].number("g") <= g) value = p.array("point")[column].number("value");
        return value;
    };

    Engine live(Json::parse("{" + settings + "}"));
    live.schedule(event(R"({"type":"bottleneck","size":10,"duration":5})"), 60);
    live.schedule(event(R"({"type":"split","demes":2})"), 20);
    live.schedule(event(R"({"type":"growth","rate":0.05,"max":300})"), 100);
    live.schedule(event(R"({"type":"sweep","s":0.3,"copies":4})"), 20);
    live.schedule(event(R"({"type":"split","demes":1})"), 150);
    live.schedule(event(R"({"type":"set","values":{"mu":0.001}})"), 40);
    const Json planned = live.state(400);
    const auto& pending = planned["pending"].array("pending");
    check(pending.size() == 6 && pending[0]["type"].string("type") == "split" && pending[1]["type"].string("type") == "sweep" &&
          pending[5]["gen"].number("gen") == 150, "planned events are in order");

    // What is foreseen is what happens.
    const Json& outlook = planned["outlook"];
    check(planned["history"].dump() == "[[0,80,1]]", "history at the start");
    check(at(outlook, 20, 2) == 1 && at(outlook, 21, 2) == 2 && at(outlook, 61) == 10 && at(outlook, 65) == 10 &&
          at(outlook, 66) == 80 && at(outlook, 400) == 300 && at(outlook, 150, 2) == 2 && at(outlook, 151, 2) == 1, "outlook");
    std::vector<double> n{80};
    for (const auto& s : live.advance(200, 1)) n.push_back(s["n"].number("n"));
    const Json done = live.state(400);
    bool same = true;
    for (std::size_t g = 1; g <= 200; ++g)
        if (g <= 100 || g > 130) same = same && at(done["history"], double(g)) == n[g] && at(outlook, double(g)) == n[g];
        else same = same && std::abs(at(done["history"], double(g)) - n[g]) <= 0.011 * n[g];   // growth, in steps of 1%
    check(same && n[100] == 80 && n[110] > 120 && n[200] == 300, "history and outlook give the sizes");
    check(done["history"].array("history").size() < 160 && done["outlook"].dump() == "[]" &&
          done["pending"].dump() == "[]" && done["log"].array("log").size() == 6, "history is brief, nothing is left to come");
    check(at(done["history"], 30, 2) == 2 && at(done["history"], 151, 2) == 1 && done["settings"]["demes"].number("demes") == 1 &&
          done["settings"]["N"].number("N") == 300, "subpopulations in the history");

    // Planning and giving the events at the start are the same.
    Json::Object saved = Json::parse("{" + settings + "}").object("saved");
    saved["events"] = done["log"];
    Engine replay(Json::parse(Json(saved).dump()));
    const auto samples = replay.advance(200, 50);
    check(replay.sample()["pi"].dump() == live.sample()["pi"].dump(), "replay of a plan: statistics");
    check(replay.state(400).dump() == live.state(400).dump(), "replay of a plan: state");
    check(samples[0]["fst"].array("fst")[0].number("fst") > 0.01 && samples[3]["fst"].is_null() &&
          samples[0]["pi_theory"].is_null(), "subpopulations drift apart, then merge");
    check(live.individuals(0)[0].deme == kNoDeme && live.genotypes(0).num_individuals() == 300, "one population at the end");

    // Splits
    Engine e(Json::parse(R"({"settings":{"N":40,"sites":20,"replicates":1,"demes":2,"mating":"sexual"}})"));
    for (const char* bad : {R"({"type":"split","demes":2})", R"({"type":"split","demes":3})", R"({"type":"split","demes":0})",
                            R"({"type":"split","demes":20})", R"({"type":"split"})", R"({"type":"set","values":{"demes":4}})"})
        check(refuses(e, [&] { e.apply(event(bad)); }), std::string("invalid split accepted: ") + bad);
    e.apply(event(R"({"type":"split","demes":6})"));
    e.advance(30, 0);
    const auto who = e.individuals(0);
    check(who[0].deme == 0 && who[6].deme == 0 && who[7].deme == 1 && who[39].deme == 5 && !e.extinct(), "every subpopulation splits");
    check(refuses(e, [&] { e.apply(event(R"({"type":"bottleneck","size":10,"duration":5})")); }), "too few for the subpopulations");
    e.apply(event(R"({"type":"split","demes":3})"));
    e.advance(5, 0);
    check(e.individuals(0)[13].deme == 0 && e.individuals(0)[14].deme == 1, "subpopulations merge");

    // Events that depend on each other
    Engine p(Json::parse(R"({"settings":{"N":100,"sites":20,"replicates":1}})"));
    p.advance(10, 0);
    p.schedule(event(R"({"type":"split","demes":4})"), 50);
    p.schedule(event(R"({"type":"split","demes":1})"), 90);
    p.schedule(event(R"({"type":"growth","rate":0.1,"max":150})"), 70);
    check(refuses(p, [&] { p.schedule(event(R"({"type":"split","demes":5})"), 60); }), "split that does not fit the current number");
    check(refuses(p, [&] { p.schedule(event(R"({"type":"split","demes":3})"), 40); }), "event that makes a planned one impossible");
    check(refuses(p, [&] { p.schedule(event(R"({"type":"bottleneck","size":6,"duration":30})"), 55); }), "bottleneck too small for the split");
    check(refuses(p, [&] { p.schedule(event(R"({"type":"growth","rate":0.1,"max":120})"), 80); }), "growth to less than the size by then");
    check(refuses(p, [&] { p.apply(event(R"({"type":"set","values":{"N":200}})")); }), "change now that makes a planned one impossible");
    check(refuses(p, [&] { p.cancel(0); }) && refuses(p, [&] { p.cancel(3); }), "cancelling an event that another needs");
    p.cancel(2);
    p.cancel(0);
    check(p.state()["pending"].array("pending").size() == 1 && p.state(100).dump().find("[[72,111,1],") != std::string::npos, "cancel");
    p.schedule(event(R"({"type":"set","values":{"N":60}})"), 5);        // in the past: now
    check(p.size() == 60 && p.state()["log"].array("log")[0]["gen"].number("gen") == 10, "an event for the past happens now");
    check(rejects(R"({"events":[{"gen":5,"type":"split","demes":2},{"gen":3,"type":"split","demes":2},{"gen":9,"type":"split","demes":1}]})") &&
          !rejects(R"({"events":[{"gen":5,"type":"split","demes":1},{"gen":3,"type":"split","demes":2}]})") &&
          rejects(R"({"events":[{"gen":1.5,"type":"split","demes":2}]})"), "events at the start are checked in order");
}

// ── Theory ──────────────────────────────────────────────────────────────────
static void test_diversity_theory() {
    // A bottleneck, with free recombination so that sites are independent.
    Engine e(Json::parse(R"({"settings":{"N":60,"sites":300,"init_sites":200,"crossovers":50,"mu":0.0002,"replicates":50},
        "events":[{"gen":20,"type":"bottleneck","size":10,"duration":10}]})"));
    for (const auto& s : e.advance(200, 20))
        near(mean(s["pi"]) / s["pi_theory"].number("pi"), 1, 0.06, "diversity against theory, generation " + s["g"].dump());
}

static void test_structure_theory() {
    Engine islands(Json::parse(R"({"settings":{"N":90,"demes":3,"migration":0.02,"sites":300,"mu":0.0002,"crossovers":20,"replicates":50}})"));
    islands.advance(300, 0);
    double fst = 0;
    const auto samples = islands.advance(300, 20);
    for (const auto& s : samples) fst += mean(s["fst"]) / double(samples.size());
    near(islands.state()["theory"]["fst"].number("fst"), 1 / (1 + 4 * 30 * 0.02 * 1.5), 1e-9, "expected Fst");
    near(fst, 1 / (1 + 4 * 30 * 0.02 * 1.5), 0.02, "Fst among islands");

    Engine selfing(Json::parse(R"({"settings":{"N":100,"mating":"selfing","selfing_rate":0.8,"sites":300,"mu":0.0002,"crossovers":20,"replicates":20}})"));
    selfing.advance(200, 0);
    near(mean(selfing.sample()["fis"]), 0.8 / 1.2, 0.03, "Fis under selfing");
}

static void test_fixation_theory() {
    near(fixation_probability(100, 0, 0.5, 0.3), 0.3, 1e-6, "fixation of a neutral allele");
    for (double s : {0.1, 0.01, -0.01, -0.5}) {
        const double expected = std::expm1(-2 * 100 * s * 0.005 ) / std::expm1(-2 * 100 * s);
        near(fixation_probability(100, s, 0.5, 0.005) / expected, 1, 1e-3, "fixation without dominance");
    }
    double fixed = 0, attempts = 0;
    for (int seed = 0; seed < 8; ++seed) {
        Engine e(Json::parse(R"({"settings":{"N":50,"sites":1,"mu":0,"replicates":50,"seed":)" + std::to_string(seed) +
                             R"(},"events":[{"gen":0,"type":"sweep","s":0.1,"h":0.5,"copies":1,"reintroduce":true}]})"));
        e.advance(1500, 0);
        const Json s = e.state()["sweep"];
        fixed    += s["fixed"].number("fixed");
        attempts += s["introductions"].number("introductions");
        check(s["fixed"].number("fixed") + s["lost"].number("lost") == s["introductions"].number("i"),
              "every introduction ends in loss or fixation");
    }
    check(fixed == 400, "every replicate ends with fixation");
    near(fixed / attempts / fixation_probability(50, 0.1, 0.5, 0.01), 1, 0.2, "chance of fixation");
}

// ── Extinction ──────────────────────────────────────────────────────────────
static void test_extinction() {
    const std::string setup = R"({"settings":{"N":10,"sites":20,"replicates":3},
        "events":[{"gen":7,"type":"sweep","s":-1,"h":1,"copies":20}]})";
    Engine e(Json::parse(setup)), stepwise(Json::parse(setup));
    e.advance(100, 10);
    for (int k = 0; k < 20; ++k) stepwise.advance(1, 1);
    check(e.extinct() && e.generation() == 8 && stepwise.generation() == 8, "extinction stops the run");
    const Json s = e.sample();
    check(s["pi"].dump() == "[null,null,null]" && e.state()["extinct"].dump() == "[true,true,true]", "extinct replicates are empty");
}

// ── Web server ──────────────────────────────────────────────────────────────
#ifdef GENSIM_HAS_SERVER
static void test_server() {
    Server server(0, find_page("test_app"));
    const std::string port = std::to_string(server.port());
    auto connect_to = [&] {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(server.port());
        check(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) == 0, "connect");
        ::fcntl(fd, F_SETFL, O_NONBLOCK);
        server.poll_once(100);
        return fd;
    };
    auto send_all = [](int fd, const std::string& s) { return ::send(fd, s.data(), s.size(), 0) == ssize_t(s.size()); };
    auto read_reply = [&](int fd) {
        std::string reply;
        char buf[65536];
        for (int k = 0; k < 1000; ++k) {
            server.poll_once(k ? 1 : 100);
            ssize_t n;
            while ((n = ::recv(fd, buf, sizeof buf, 0)) > 0) reply.append(buf, std::size_t(n));
            if (n == 0) break;
        }
        ::close(fd);
        return reply;
    };
    auto request = [&](const std::string& text) {
        const int fd = connect_to();
        check(send_all(fd, text), "send");
        return read_reply(fd);
    };
    auto post = [&](const std::string& path, const std::string& body, const std::string& extra = "",
                    const std::string& type = "application/json") {
        return request("POST " + path + " HTTP/1.1\r\nHost: localhost:" + port + "\r\n" + extra +
                       "Content-Type: " + type + "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
    };
    auto status = [](const std::string& reply) { return reply.substr(0, 12) == "HTTP/1.1 200" ? 200 : std::atoi(reply.substr(9, 3).c_str()); };
    auto body = [](const std::string& reply) { return Json::parse(reply.substr(reply.find("\r\n\r\n") + 4)); };

    const int idle = connect_to();               // must not hold up the others
    const std::string page = request("GET / HTTP/1.1\r\nHost: 127.0.0.1:" + port + "\r\n\r\n");
    check(status(page) == 200 && page.find("</html>") != page.npos, "page");
    check(status(request("GET /x HTTP/1.1\r\nHost: localhost:" + port + "\r\n\r\n")) == 404, "unknown path");
    check(status(request("GET / HTTP/1.1\r\nHost: example.com\r\n\r\n")) == 403, "foreign host name");
    check(status(request("nonsense\r\n\r\n")) == 400, "malformed request");
    check(status(request("PUT / HTTP/1.1\r\nHost: localhost:" + port + "\r\n\r\n")) == 405, "other method");
    check(status(post("/api/create", "{}", "Origin: http://example.com\r\n")) == 403, "request from another site");
    check(status(post("/api/create", "{}", "", "text/plain")) == 415, "other content type");
    check(status(post("/api/create", "{")) == 400, "invalid JSON");
    check(status(post("/api/other", "{}")) == 404, "unknown request");
    check(status(request("POST /api/create HTTP/1.1\r\nHost: localhost:" + port +
                         "\r\nContent-Type: application/json\r\nContent-Length: 99999999\r\n\r\n")) == 413, "too large");

    const auto made = body(post("/api/create", R"({"settings":{"N":20,"sites":50}})", "Origin: http://localhost:" + port + "\r\n"));
    const std::string id = Json(made["id"]).dump();
    const std::string advance = R"({"id":)" + id + R"(,"generations":10,"every":5,"budget_ms":1000})";
    const auto run = body(post("/api/advance", advance));
    check(run["samples"].array("samples").size() == 2 && run["state"]["generation"].number("g") == 10, "advance");
    check(status(post("/api/event", R"({"id":)" + id + R"(,"event":{"type":"sweep","s":9}})")) == 400, "invalid event");
    check(status(post("/api/ld", R"({"id":)" + id + "}")) == 200, "LD");
    const auto plan = body(post("/api/event", R"({"id":)" + id + R"(,"gen":40,"until":100,"event":{"type":"bottleneck","size":4,"duration":5}})"));
    check(plan["state"]["pending"].array("pending").size() == 1 && plan["state"]["outlook"].dump() == "[[41,4,1],[46,20,1]]", "planned event");
    check(status(post("/api/event", R"({"id":)" + id + R"(,"gen":-1,"event":{"type":"split","demes":2}})")) == 400, "invalid generation");
    check(status(post("/api/cancel", R"({"id":)" + id + R"(,"index":1})")) == 400, "no such planned event");
    check(body(post("/api/cancel", R"({"id":)" + id + R"(,"index":0})"))["state"]["pending"].dump() == "[]", "cancel");

    // A request arriving in pieces
    const int slow = connect_to();
    const std::string text = "POST /api/advance HTTP/1.1\r\nHost: localhost:" + port +
        "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(advance.size()) + "\r\n\r\n" + advance;
    for (std::size_t k = 0; k < text.size(); k += 50) {
        check(send_all(slow, text.substr(k, 50)), "send");
        if (k + 50 < text.size()) server.poll_once(100);
    }
    check(body(read_reply(slow))["state"]["generation"].number("g") == 20, "request in pieces");

    auto save = [&](const std::string& what) { return post("/api/export", "{" + what + ",\"id\":" + id + "}"); };
    const std::string vcf = save(R"("format":"vcf","replicates":[2],"sample":3)");
    check(vcf.find("filename=\"gensim-2.vcf\"") != vcf.npos && vcf.find("\r\n\r\n##fileformat=VCFv4.2\n") != vcf.npos, "export one file");
    const std::string all = save(R"("format":"plink")");
    check(all.find("filename=\"gensim-plink.zip\"") != all.npos && all.find("\r\n\r\nPK\3\4") != all.npos &&
          all.find("gensim-5.map") != all.npos, "export all replicates");
    if (const char* file = std::getenv("GENSIM_ZIP")) std::ofstream(file, std::ios::binary) << all.substr(all.find("\r\n\r\n") + 4);
    check(status(save(R"("format":"trees","replicates":[1])")) == 200, "export a genealogy");
    for (const char* bad : {R"("format":"exe")", R"("format":"vcf","replicates":[6])", R"("format":"vcf","replicates":[])",
                            R"("format":"vcf","replicates":[1.5])", R"("format":"vcf","sample":0)"})
        check(status(save(bad)) == 400, std::string("invalid export accepted: ") + bad);

    // Old simulations make way; an invalid replacement does not remove the old one.
    check(status(post("/api/create", R"({"settings":{"N":1},"replaces":)" + id + "}")) == 400, "invalid replacement");
    check(status(post("/api/advance", advance)) == 200, "still there");
    check(status(post("/api/create", R"({"replaces":)" + id + "}")) == 200, "replacement");
    check(status(post("/api/advance", advance)) == 410, "replaced");
    ::close(idle);
}
#else
static void test_server() {}
#endif

int main() {
    test_json();
    test_settings();
    test_genotypes();
    test_variations();
    test_trait();
    test_chromosomes();
    test_census();
    test_repeatable();
    test_large();
    test_sizes();
    test_plan();
    test_diversity_theory();
    test_structure_theory();
    test_fixation_theory();
    test_extinction();
    test_server();
    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
