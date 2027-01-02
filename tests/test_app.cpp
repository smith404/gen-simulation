// =============================================================================
// test_app.cpp — Checks on the app behind `gensim serve` and `gensim run`.
// Exits non-zero on failure.
//
//   g++ -O2 -std=c++20 -Iinclude -pthread -o test_app tests/test_app.cpp
//   ./test_app
// =============================================================================
#include "../src/app/cli.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <chrono>
#include <functional>
#include <map>
#include <random>
#include <thread>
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
    LiveRecombination rec{{2.0}, 3, 0, 0, {}};                       // chromosomes of 33, 33 and 34 sites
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

// ── More models: sex chromosomes, hotspots, ways to select and to migrate ───
static void test_models() {
    // What cannot be.
    check(rejects(R"({"settings":{"chromosomes":3,"sex_chromosomes":1}})") &&
          rejects(R"({"settings":{"chromosomes":2,"sex_chromosomes":1,"mating":"sexual"}})") &&
          rejects(R"({"settings":{"sites":10,"hotspots":10}})") &&
          rejects(R"({"settings":{"selection":"lottery"}})") &&
          rejects(R"({"settings":{"migration_pattern":"ring"}})") &&
          rejects(R"({"settings":{"fitness":"trait_sideways"}})") &&
          rejects(R"({"settings":{"chromosomes":3,"sex_chromosomes":1,"mating":"sexual"},
                      "events":[{"gen":5,"type":"set","values":{"mating":"random"}}]})") &&
          rejects(R"({"settings":{"N":50},"events":[{"gen":5,"type":"set","values":{"sex_chromosomes":1}}]})"),
          "impossible models are refused");

    // Sex chromosomes: three chromosomes of 200 sites, the last two X and Y.
    {
        Engine e(Json::parse(R"({"settings":{"N":100,"sites":600,"chromosomes":3,"sex_chromosomes":1,"mating":"sexual",
            "mu":2e-4,"replicates":20,"init_sites":60}})"));
        e.advance(600, 0);
        double a = 0, x = 0, y = 0;
        std::size_t samples = 0;
        for (const Json& s : e.advance(900, 50)) { a += mean(s["pi_auto"]); x += mean(s["pi_x"]); y += mean(s["pi_y"]); ++samples; }
        // Heterozygosity θ/(1 + θ) with θ = 4Nμ for 2N copies, 3N for the X and N/2 for the Y.
        near(a / double(samples), 0.08 / 1.08, 0.010, "sex chromosomes: diversity of the autosomes");
        near(x / double(samples), 0.06 / 1.06, 0.008, "sex chromosomes: diversity of the X");
        near(y / double(samples), 0.02 / 1.02, 0.004, "sex chromosomes: diversity of the Y");
        bool only_where_they_exist = true;
        std::size_t on_x = 0, on_y = 0;
        const DenseHaplotypes& g = e.genotypes(0);
        for (std::size_t h = 0; h < g.num_haplotypes(); ++h) {
            const bool fathers_in_son = h % 2 == 1 && (h / 2) % 2 == 1;
            for (std::size_t site = 400; site < 600; ++site) {
                const bool mutated = g.get(h, site) != kRefAllele;
                if (mutated && !fathers_in_son) only_where_they_exist = false;
                on_y += mutated;
            }
            for (std::size_t site = 200; site < 400; ++site) {
                const bool mutated = g.get(h, site) != kRefAllele;
                if (mutated && fathers_in_son) only_where_they_exist = false;
                on_x += mutated;
            }
        }
        check(only_where_they_exist && on_x > 0 && on_y > 0, "sex chromosomes: males have one X and one Y, females two X");
        const std::string vcf = e.export_genotypes("vcf", "a", 0).at(0).bytes;
        check(vcf.find("\nX\t") != std::string::npos && vcf.find("\nY\t") != std::string::npos, "sex chromosomes: named in VCF files");
        check(e.export_genotypes("plink", "a", 0, 10).size() == 2, "sex chromosomes: PLINK files");
        check(!e.ld_decay().array("ld").empty() && !e.ld_along().array("ld").empty(), "sex chromosomes: linkage on the autosomes");

        // A mutation on the X is followed among the copies that exist.
        Engine t(Json::parse(R"({"settings":{"N":40,"sites":60,"chromosomes":3,"sex_chromosomes":1,"mating":"monogamous","mu":0,"replicates":2},
            "events":[{"gen":0,"type":"sweep","s":0,"copies":20000,"site":30}]})"));
        near(mean(t.advance(2, 2).at(0)["track"]), 1, 0, "sex chromosomes: all 60 copies of the X carry the mutation");
        t.apply(event(R"({"type":"sweep","s":0,"copies":7,"site":50})"));
        near(mean(t.sample()["track"]), 7.0 / 20, 0, "sex chromosomes: 7 of the 20 Y");
        auto trees = Engine(Json::parse(R"({"settings":{"N":30,"sites":60,"chromosomes":3,"sex_chromosomes":1,"mating":"sexual","mu":1e-3,"replicates":1}})"), true);
        trees.advance(20, 0);
        check(trees.export_genotypes("trees", "a", 0).at(0).bytes.size() > 1000, "sex chromosomes: genealogy");
    }

    // An allele with one copy has its whole effect: a recessive lethal on the X kills sons.
    {
        Engine e(Json::parse(R"({"settings":{"N":400,"sites":30,"chromosomes":3,"sex_chromosomes":1,"mating":"sexual","mu":0,"replicates":1},
            "events":[{"gen":0,"type":"sweep","s":-1,"h":0,"copies":200,"site":15}]})"));
        e.advance(1, 0);
        const DenseHaplotypes& g = e.genotypes(0);
        std::size_t in_sons = 0, in_daughters = 0;
        for (std::size_t i = 0; i < 400; ++i) {
            const std::size_t copies = (g.get(2 * i, 15) != kRefAllele) + (g.get(2 * i + 1, 15) != kRefAllele);
            (i % 2 ? in_sons : in_daughters) += copies;
        }
        // Sons get it from their mothers, who all live; daughters never from their fathers, who died.
        check(in_sons > 20 && in_daughters > 20, "sex chromosomes: carriers are born");
        const double before = mean(e.sample()["track"]);
        e.advance(1, 0);
        check(mean(e.sample()["track"]) < before * 0.85, "sex chromosomes: a lethal on the single X is removed");
    }

    // Hotspots: crossovers gather in the middle of the genome.
    {
        LiveRecombination rec{{3.0}, 1, 1, 1.0, {}};
        std::mt19937_64 rng(1);
        bool there = true;
        std::size_t some = 0, mixed = 0;
        for (int k = 0; k < 2000; ++k) {
            const auto bps = rec.breakpoints(1000, rng);
            for (const SiteIndex bp : bps) there = there && bp == 500;
            there = there && bps.size() <= 1;
            some += bps.size();
        }
        near(double(some) / 2000, (1 - std::exp(-6.0)) / 2, 0.04, "hotspots: an odd number of crossovers in one place is one");
        rec.hotspot_share = 0.5;
        rec.hotspots = 4;
        rec.crossovers.expected_breakpoints = 0.2;     // rarely two in one place
        std::size_t all = 0;
        for (int k = 0; k < 20000; ++k)
            for (const SiteIndex bp : rec.breakpoints(1000, rng)) { mixed += bp % 200 == 0; ++all; }
        near(double(mixed) / double(all), 0.5, 0.06, "hotspots: their share of the crossovers");
        check(there && hotspot_site(0, 1000, 4) == 200 && hotspot_site(3, 1000, 4) == 800, "hotspots divide the genome evenly");

        Engine e(Json::parse(R"({"settings":{"N":200,"sites":1200,"init_sites":600,"mu":0,"crossovers":2,"hotspots":2,
            "hotspot_share":1,"replicates":1}})"));
        e.advance(150, 0);
        double at = 0, elsewhere = 0;
        std::size_t n_at = 0, n_elsewhere = 0;
        const Json along = e.ld_along();
        for (const Json& p : along.array("ld")) {
            const double site = p.array("point").at(0).number("site"), r2 = p.array("point").at(1).number("r2");
            if (site == 400 || site == 800) { at += r2; ++n_at; } else { elsewhere += r2; ++n_elsewhere; }
        }
        check(n_at == 2 && n_elsewhere > 30 && at / double(n_at) < 0.25 * elsewhere / double(n_elsewhere),
              "hotspots: linkage breaks down across them");
    }

    // Who breeds.
    {
        const std::vector<Fitness> fit = {0.5, 0, 3, 1, 2, 0, 1.5, 0.1};
        std::mt19937_64 rng(2);
        LiveSelection best{LiveSelection::Truncation, 0.25, 3};
        LiveSelection rounds{LiveSelection::Tournament, 0.25, 40};
        auto top = best.prepare(fit);
        auto winner = rounds.prepare(fit);
        bool right = true;
        std::size_t wins = 0;
        for (int k = 0; k < 500; ++k) {
            const std::size_t a = top(rng), b = winner(rng);
            right = right && (a == 2 || a == 4) && fit[b] > 0;
            wins += b == 2;
        }
        check(right && wins > 450, "selection: the best share, or the winner of a tournament");
        best.share = 1;
        auto viable = best.prepare(fit);
        for (int k = 0; k < 200; ++k) right = right && fit[viable(rng)] > 0;
        bool extinct = false;
        try { (void)rounds.prepare({0, 0}); } catch (const ExtinctionError&) { extinct = true; }
        check(right && extinct, "selection: nobody breeds with fitness 0");

        // Breeding from the best fifth: the trait responds, and less so when it is partly environmental.
        auto gain = [](const char* more) {
            Engine e(Json::parse(std::string(R"({"settings":{"N":400,"sites":400,"init_sites":200,"mu":0,"crossovers":20,"replicates":6,
                "fitness":"trait_directional","effect_sd":0.3,)") + more + "}}"));
            const Json end = e.advance(10, 10).at(0);
            return std::pair{mean(end["trait_mean"]), end["h2"].is_null() ? 1.0 : mean(end["h2"])};
        };
        const auto inherited = gain(R"("selection":"truncation","breeding_share":0.2)");
        const auto partly    = gain(R"("selection":"truncation","breeding_share":0.2,"env_sd":6)");
        const auto gentle    = gain(R"("selection":"proportional","width":50)");
        const auto rivals    = gain(R"("selection":"tournament","tournament_size":5)");
        check(inherited.first > 5 && partly.first > 0.5 && partly.first < 0.6 * inherited.first && gentle.first < 0.3 * inherited.first &&
              rivals.first > 3, "selection: the trait responds to breeding from the best");
        check(partly.second > 0.02 && partly.second < 0.5 && inherited.second == 1, "environment: the heritability is below 1");

        // Selection away from a value keeps more variance than selection towards it.
        auto variance = [](const char* fitness) {
            Engine e(Json::parse(std::string(R"({"settings":{"N":300,"sites":200,"init_sites":100,"mu":0,"crossovers":20,"replicates":8,
                "effect_sd":0.5,"width":2,"fitness":")") + fitness + "\"}}"));
            return mean(e.advance(40, 40).at(0)["trait_var"]);
        };
        check(variance("trait_disruptive") > 1.5 * variance("trait"), "selection away from a value spreads the trait");
    }

    // Heterozygotes fittest: both alleles stay, at h / (2h − 1).
    {
        Engine e(Json::parse(R"({"settings":{"N":1000,"mu":0,"sites":10,"replicates":8},
            "events":[{"gen":0,"type":"sweep","s":0.05,"h":3,"copies":200}]})"));
        const Json end = e.advance(400, 400).at(0);
        near(end["track_theory"].number("theory"), 0.6, 0.01, "heterozygote advantage: expected frequency");
        near(mean(end["track"]), 0.6, 0.06, "heterozygote advantage: simulated frequency");
    }

    // Migration between neighbours only leaves the populations more different.
    {
        auto fst = [](const char* pattern) {
            Engine e(Json::parse(std::string(R"({"settings":{"N":480,"demes":8,"migration":0.05,"init_sites":100,"sites":400,"mu":1e-4,
                "replicates":8,"migration_pattern":")") + pattern + "\"}}"));
            e.advance(300, 0);
            double sum = 0;
            for (const Json& s : e.advance(200, 20)) sum += mean(s["fst"]);
            return std::pair{sum / 10, !e.state()["theory"]["fst"].is_null()};
        };
        const auto island = fst("island"), row = fst("stepping");
        check(row.first > 1.4 * island.first && island.second && !row.second, "migration between neighbours: higher Fst, " +
              std::to_string(row.first) + " and " + std::to_string(island.first));
    }

    // All of it repeats.
    auto run = [] {
        Engine e(Json::parse(R"({"settings":{"N":120,"sites":300,"chromosomes":4,"sex_chromosomes":1,"mating":"sexual","demes":3,
            "migration_pattern":"stepping","hotspots":3,"hotspot_share":0.7,"fitness":"trait","env_sd":1,"selection":"tournament",
            "mu":1e-3,"init_sites":50,"replicates":3},
            "events":[{"gen":10,"type":"set","values":{"selection":"truncation","env_sd":0.5,"hotspot_share":0.2}},
                      {"gen":20,"type":"set","values":{"fitness":"trait_disruptive","migration_pattern":"island"}}]})"));
        std::string out;
        for (const Json& s : e.advance(40, 5)) out += Json(s).dump();
        return out + e.ld_along().dump();
    };
    check(run() == run() && run().find("\"h2\"") != std::string::npos, "the new models are repeatable");
}

// ── Analyses: Tajima's D, Fst of pairs, principal components, family trees ──
// ── A young pair of sex chromosomes ─────────────────────────────────────────
static void test_young_pair() {
    check(rejects(R"({"settings":{"sex_locus":1}})") &&
          rejects(R"({"settings":{"sex_locus":1,"mating":"selfing"}})") &&
          rejects(R"({"settings":{"sex_locus":1,"mating":"sexual","chromosomes":3,"sex_chromosomes":1}})") &&
          rejects(R"({"settings":{"sex_locus":1,"mating":"sexual","sites":10,"chromosomes":5}})") &&
          rejects(R"({"settings":{"mating":"sexual"},"events":[{"gen":5,"type":"set","values":{"sex_locus":1}}]})") &&
          rejects(R"({"settings":{"mating":"sexual"},"events":[{"gen":5,"type":"sweep","s":0.1,"near_sex":0.5}]})") &&
          rejects(R"({"settings":{},"events":[{"gen":5,"type":"sweep","s":0.1,"antagonistic":true}]})") &&
          rejects(R"({"settings":{"mating":"sexual","fitness":"trait"},"events":[{"gen":5,"type":"sweep","s":0.1,"antagonistic":true}]})") &&
          rejects(R"({"settings":{"sex_locus":1,"mating":"sexual","arrest":1.5}})"),
          "young pair: invalid settings are refused");

    // Sex is inherited: sons are those who got the male allele from their father.
    {
        Engine e(Json::parse(R"({"settings":{"N":300,"sites":400,"chromosomes":2,"sex_locus":1,"mating":"sexual","mu":0,"replicates":4,"seed":2}})"));
        const Json first = e.sample();
        check(mean(first["males"]) == 0.5 && mean(first["seg"]) == 0 && mean(first["pi"]) == 0, "young pair: half are male at first; the deciding site is no variation");
        bool valid = true, varies = false;
        double least = 1, most = 0;
        for (int g = 0; g < 40; ++g) {
            e.advance(1, 0);
            const Json s = e.sample();
            for (const Json& m : s["males"].array("males")) {
                least = std::min(least, m.number("m"));
                most = std::max(most, m.number("m"));
                varies = varies || m.number("m") != 0.5;
            }
            for (std::size_t r = 0; r < 4; ++r) {
                const DenseHaplotypes& h = e.genotypes(r);
                std::size_t males = 0;
                for (std::size_t i = 0; i < 300; ++i) {
                    valid = valid && h.get(2 * i, 300) == kRefAllele;            // never from the mother
                    males += h.get(2 * i + 1, 300) != kRefAllele;
                }
                valid = valid && double(males) / 300 == s["males"].array("males")[r].number("m");
            }
            valid = valid && mean(s["seg"]) == 0;
        }
        check(valid, "young pair: the male allele is on the father's haplotype of the males only");
        check(varies && least > 0.35 && most < 0.65, "young pair: the share of males varies by chance: " + std::to_string(least) + " to " + std::to_string(most));
    }

    // Without crossovers in males, the Y copies gather harmful mutations and lose diversity; with them, they are as the X.
    auto ratio = [](double arrest) {
        Json::Object settings = Json::parse(R"({"N":200,"sites":400,"chromosomes":2,"sex_locus":1,"mating":"sexual","mu":2e-4,"crossovers":2,
            "frac_deleterious":0.7,"mean_deleterious":0.01,"replicates":8,"seed":4})").object("settings");
        settings["arrest"] = arrest;
        Engine e(Json(Json::Object{{"settings", settings}}));
        e.advance(300, 0);
        double lx = 0, ly = 0, px = 0, py = 0;
        for (int k = 0; k < 20; ++k) {
            e.advance(10, 0);
            const Json s = e.sample();
            lx += mean(s["load_x"]); ly += mean(s["load_y"]); px += mean(s["pi_x"]); py += mean(s["pi_y"]);
        }
        return std::array<double, 4>{ly / lx, py / px, lx, px};
    };
    const auto arrested = ratio(0.8), free = ratio(0);
    check(arrested[0] > 1.15 && arrested[1] < 0.6, "young pair: the Y degenerates where it does not recombine: " +
          std::to_string(arrested[0]) + " times the harmful mutations, " + std::to_string(arrested[1]) + " of the diversity");
    check(std::abs(free[0] - 1) < 0.08 && std::abs(free[1] - 1) < 0.12 && free[2] > 0.1 && free[3] > 0.001,
          "young pair: with crossovers everywhere the Y is like the X: " + std::to_string(free[0]) + ", " + std::to_string(free[1]));

    // The part without crossovers can grow while the simulation runs, and sizes can change.
    {
        Engine e(Json::parse(R"({"settings":{"N":200,"sites":300,"chromosomes":3,"sex_locus":1,"mating":"monogamous","mu":1e-4,"replicates":3,"demes":2},
            "events":[{"gen":20,"type":"set","values":{"arrest":0.5}},{"gen":30,"type":"bottleneck","size":40,"duration":10},
                      {"gen":50,"type":"growth","rate":0.1,"max":400}]})"));
        e.advance(80, 0);
        const Json s = e.sample(), state = e.state(80);
        check(state["settings"]["arrest"].number("arrest") == 0.5 && s["n"].number("n") > 200 && !e.extinct() &&
              mean(s["males"]) > 0.4 && mean(s["males"]) < 0.6 && mean(s["pi_y"]) >= 0, "young pair: events while it runs");
        const DenseHaplotypes& h = e.genotypes(0);
        std::size_t males = 0;
        for (std::size_t i = 0; i < h.num_individuals(); ++i) males += h.get(2 * i + 1, 250) != kRefAllele;
        check(double(males) / double(h.num_individuals()) == s["males"].array("males")[0].number("m"), "young pair: sexes follow the genotypes after a change of size");
    }

    // A mutation that is good for males and bad for females
    {
        const std::string both = R"("N":200,"sites":100,"mating":"sexual","mu":0,"replicates":1},
            "events":[{"gen":0,"type":"sweep","s":0.5,"h":0.5,"copies":400)";
        Engine plain(Json::parse("{\"settings\":{" + both + "}]}")), sa(Json::parse("{\"settings\":{" + both + ",\"antagonistic\":true}]}"));
        plain.advance(1, 0);                                   // carries out the event, then one generation
        Engine fresh(Json::parse("{\"settings\":{" + both + ",\"antagonistic\":true}]}"));
        fresh.apply(Json::parse(R"({"type":"sweep","s":0.5,"h":0.5,"copies":400,"antagonistic":true})"));
        near(mean(fresh.sample()["w"]), 1.0, 1e-12, "antagonistic: males gain what females lose");
        Engine usual(Json::parse(R"({"settings":{"N":200,"sites":100,"mating":"sexual","mu":0,"replicates":1}})"));
        usual.apply(Json::parse(R"({"type":"sweep","s":0.5,"h":0.5,"copies":400})"));
        near(mean(usual.sample()["w"]), 1.5, 1e-12, "antagonistic: unlike an ordinary mutation");
        check(fresh.state(10)["sweep"]["antagonistic"].boolean("a") && fresh.sample()["track_theory"].is_null() &&
              !usual.state(10)["sweep"]["antagonistic"].boolean("a"), "antagonistic: said so in the state, without an expectation");
        (void)sa;
    }
    // Next to the deciding site of a pair that does not recombine in males, it ends on every Y and on no X.
    {
        Engine e(Json::parse(R"({"settings":{"N":400,"sites":200,"chromosomes":2,"sex_locus":1,"arrest":1,"mating":"sexual","mu":0,"replicates":6,"seed":3},
            "events":[{"gen":1,"type":"sweep","s":0.4,"h":0.5,"copies":20,"near_sex":0,"antagonistic":true,"reintroduce":true}]})"));
        e.advance(150, 0);
        const Json s = e.sample();
        std::size_t on_all_y = 0;
        for (std::size_t r = 0; r < 6; ++r) {
            const DenseHaplotypes& h = e.genotypes(r);
            std::size_t y = 0, y_with = 0, x_with = 0;
            for (std::size_t i = 0; i < 400; ++i) {
                const bool male = h.get(2 * i + 1, 150) != kRefAllele;
                y += male;
                y_with += male && h.get(2 * i + 1, 151) != kRefAllele;
                x_with += (h.get(2 * i, 151) != kRefAllele) + (!male && h.get(2 * i + 1, 151) != kRefAllele);
            }
            on_all_y += y_with == y && x_with < 40;
        }
        check(on_all_y >= 5, "antagonistic: next to the deciding site it takes over the Y: in " + std::to_string(on_all_y) + " of 6");
        near(mean(s["track"]), 0.25, 0.04, "antagonistic: that is a quarter of the copies");
        check(mean(s["w"]) > 1.05, "antagonistic: and males are fitter for it");
    }

    // Repeatable, also with the genealogy recorded and on several threads
    {
        const std::string setup = R"({"settings":{"N":150,"sites":300,"chromosomes":3,"sex_locus":1,"arrest":0.5,"mating":"sexual","mu":2e-4,
            "frac_deleterious":0.5,"replicates":3},"events":[{"gen":10,"type":"sweep","s":0.2,"near_sex":0.3,"antagonistic":true,"copies":30}]})";
        auto run = [&](bool trees, bool large) {
            Json::Object o = Json::parse(setup).object("setup");
            Json::Object settings = o["settings"].object("settings");
            if (large) settings["large"] = 1;
            o["settings"] = settings;
            Engine e(Json(o), trees);
            e.advance(40, 0);
            if (trees) check(!e.export_genotypes("trees", "t", 0, 0).empty(), "young pair: genealogy");
            return e.sample().dump();
        };
        const std::string once = run(false, false);
        check(once == run(false, false) && once == run(true, false), "young pair: repeatable, with or without the genealogy");
        check(run(false, true) == run(false, true), "young pair: repeatable on several threads");
    }
}

static void test_analysis() {
    // The same values as the library's own functions give.
    {
        Engine e(Json::parse(R"({"settings":{"N":90,"sites":300,"demes":3,"migration":0.01,"mu":5e-4,"init_sites":60,"replicates":1}})"));
        const Json last = e.advance(150, 150).at(0);
        const DenseHaplotypes& g = e.genotypes(0);
        near(mean(last["tajd"]), compute_summary(g).tajimas_d, 1e-9, "Tajima's D as in the library");
        const Json state = e.state();
        const auto& rows = state["fst_pairs"].array("rows");
        auto members = [](std::size_t d) {
            std::vector<std::size_t> m(30);
            std::iota(m.begin(), m.end(), 30 * d);
            return m;
        };
        bool same = rows.size() == 3;
        for (std::size_t x = 0; x < 3 && same; ++x)
            for (std::size_t y = 0; y < 3; ++y) {
                const double value = rows[x].array("row").at(y).number("fst");
                same = same && std::abs(value - (x == y ? 0 : hudson_fst(g, members(x), members(y)))) < 1e-9;
            }
        check(same, "Fst between pairs of subpopulations as in the library");
        check(Engine(Json::parse(R"({"settings":{"N":50}})")).state()["fst_pairs"].is_null(), "no pairs without subpopulations");
    }
    // Tajima's D is near 0 at equilibrium and negative after growth from a few.
    {
        Engine steady(Json::parse(R"({"settings":{"N":100,"sites":2000,"mu":1e-4,"replicates":20}})"));
        steady.advance(800, 0);
        double d = 0;
        for (const Json& s : steady.advance(200, 20)) d += mean(s["tajd"]) / 10;
        near(d, 0, 0.35, "Tajima's D at equilibrium");
        Engine grown(Json::parse(R"({"settings":{"N":20,"sites":500,"mu":5e-4,"replicates":10},
            "events":[{"gen":300,"type":"set","values":{"N":1000}}]})"));
        check(mean(grown.advance(340, 340).at(0)["tajd"]) < -0.8, "Tajima's D after sudden growth");
    }
    // Principal components: two populations that have long been apart.
    {
        Engine e(Json::parse(R"({"settings":{"N":120,"sites":800,"demes":2,"migration":0,"mu":2e-4,"init_sites":100,"replicates":1}})"));
        e.advance(300, 0);
        const Json pca = e.pca();
        const auto& points = pca["points"].array("points");
        bool apart = points.size() == 120;
        double dot = 0, lengths[2] = {0, 0};
        for (const Json& point : points) {
            const auto& p = point.array("point");
            const double x = p.at(0).number("x"), y = p.at(1).number("y");
            const auto& first_point = points[0].array("p");
            const bool same_deme = p.at(2).number("deme") == first_point.at(2).number("deme");
            const bool same_side = (x > 0) == (first_point.at(0).number("x") > 0);
            apart = apart && same_deme == same_side;
            dot += x * y;
            lengths[0] += x * x;
            lengths[1] += y * y;
        }
        const double first = pca["explained"].array("e").at(0).number("e"), second = pca["explained"].array("e").at(1).number("e");
        check(apart, "principal components: the first one tells the subpopulations apart");
        check(first > 0.15 && second > 0 && second < first && first + second < 1, "principal components: shares of the variation");
        check(std::abs(dot) < 1e-6 * std::sqrt(lengths[0] * lengths[1]), "principal components: at right angles");
        check(e.pca().dump() == pca.dump(), "principal components: repeatable");
        check(Engine(Json::parse(R"({"settings":{"N":40,"mu":0}})")).pca()["points"].array("p").empty(), "principal components: none without variation");
    }
    // Family tree at the site of a mutation that arose once.
    {
        Engine e(Json::parse(R"({"settings":{"N":60,"sites":100,"mu":0,"crossovers":2,"replicates":2,"demes":2,"migration":0.1},
            "events":[{"gen":40,"type":"sweep","s":0.4,"copies":1,"site":70,"reintroduce":true}]})"));
        e.advance(54, 0);
        const Engine::Ancestry a = e.ancestry(20);
        const Json tree = e.family_tree(a, 70);
        const auto& nodes = tree["nodes"].array("nodes");
        struct Node { long parent; double age; };
        std::vector<Node> t;
        bool sound = a.who.size() == 20 && nodes.size() >= 40 && a.generation == 54;
        std::vector<std::size_t> carriers;
        for (std::size_t k = 0; k < nodes.size(); ++k) {
            const auto& n = nodes[k].array("node");
            t.push_back({n.at(0).is_null() ? -1 : long(n.at(0).number("parent")), n.at(1).number("age")});
            if (k < 40) {
                const std::size_t h = std::size_t(n.at(2).number("haplotype"));
                sound = sound && n.size() == 5 && t[k].age == 0 && h == 2 * a.who[k / 2] + k % 2 &&
                        n.at(3).number("deme") == double(h / 2 / 30 + 1) &&
                        n.at(4).boolean("mutated") == (e.genotypes(0).get(h, 70) != kRefAllele);
                if (n.at(4).boolean("mutated")) carriers.push_back(k);
            } else {
                sound = sound && n.size() == 2;
            }
        }
        std::vector<std::size_t> children(t.size(), 0);
        for (const Node& n : t) {
            if (n.parent < 0) continue;
            sound = sound && std::size_t(n.parent) >= 40 && t[std::size_t(n.parent)].age > n.age;
            ++children[std::size_t(n.parent)];
        }
        for (std::size_t k = 40; k < t.size(); ++k) sound = sound && (children[k] >= 2 || (t[k].parent < 0 && children[k] == 1));
        check(sound, "family tree: ancestors are older and are where lines meet");

        // The carriers of the mutation, and nobody else, descend from one ancestor younger than it.
        auto ancestors = [&](std::size_t k) {
            std::vector<std::size_t> up;
            for (long u = long(k); u >= 0; u = t[std::size_t(u)].parent) up.push_back(std::size_t(u));
            return up;
        };
        bool clade = carriers.size() >= 2 && carriers.size() < 40;
        if (clade) {
            std::vector<std::size_t> common = ancestors(carriers[0]);
            for (const std::size_t c : carriers) {
                const auto mine = ancestors(c);
                std::erase_if(common, [&](std::size_t u) { return std::find(mine.begin(), mine.end(), u) == mine.end(); });
            }
            clade = !common.empty() && t[common.front()].age <= 14;
            if (clade)
                for (std::size_t k = 0; k < 40; ++k) {
                    const auto mine = ancestors(k);
                    const bool below = std::find(mine.begin(), mine.end(), common.front()) != mine.end();
                    clade = clade && below == (std::find(carriers.begin(), carriers.end(), k) != carriers.end());
                }
        }
        check(clade, "family tree: the carriers of a mutation are one branch, " + std::to_string(carriers.size()) + " of 40");
        check(e.family_tree(a, 3).dump() != tree.dump() && e.family_tree(e.ancestry(20), 70).dump() == tree.dump(),
              "family tree: differs between sites, and repeats");
        bool refused = false;
        try { (void)e.family_tree(a, 100); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "family tree: no such site");

        // Long after the start, all have one ancestor in common.
        Engine old(Json::parse(R"({"settings":{"N":20,"sites":40,"mu":1e-3,"replicates":1}})"), true);
        old.advance(400, 0);
        std::size_t roots = 0;
        const Json all = old.family_tree(old.ancestry(50), 10);
        for (const Json& n : all["nodes"].array("nodes")) roots += n.array("n").at(0).is_null();
        check(roots == 1 && all["nodes"].array("nodes").size() <= 79 && all["nodes"].array("nodes").size() > 40, "family tree: one common ancestor");
    }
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

    // Overlapping generations: less diversity, as expected, and the expectation follows.
    Engine overlap(Json::parse(R"({"settings":{"N":100,"survival":0.5,"sites":2000,"mu":0.00005,"crossovers":5,"replicates":12}})"));
    overlap.advance(2500, 0);
    double pi = 0;
    for (int k = 0; k < 10; ++k) {
        overlap.advance(50, 0);
        pi += mean(overlap.sample()["pi"]) / 10;
    }
    const double expected = overlap.sample()["pi_theory"].number("pi_theory");
    near(expected, 4 * 100 * 0.00005 / 1.5, 0.0008, "expected diversity with overlapping generations");
    near(pi, expected, 0.0015, "diversity with overlapping generations");
    check(rejects(R"({"settings":{"survival":0.99}})") && rejects(R"({"settings":{"survival":0.5,"sex_locus":1,"mating":"sexual","chromosomes":2}})") &&
          !rejects(R"({"settings":{"survival":0.5,"mating":"sexual","chromosomes":3,"sex_chromosomes":1}})"),
          "survival has its limits");

    // Off, it changes nothing; and it can be changed while running.
    auto course = [](const char* settings, bool later) {
        Engine e(Json::parse(settings));
        e.advance(30, 0);
        if (later) e.apply(Json::parse(R"({"type":"set","values":{"survival":0.8}})"));
        e.advance(30, 0);
        return e.sample().dump();
    };
    const char* plain = R"({"settings":{"N":100,"sites":300,"mu":0.0002}})";
    check(course(plain, false) == course(R"({"settings":{"N":100,"sites":300,"mu":0.0002,"survival":0}})", false), "survival 0 changes nothing");
    check(course(plain, true) != course(plain, false), "survival can be set while running");

    // A favoured allele spreads more slowly, as expected.
    Engine sweep(Json::parse(R"({"settings":{"N":2000,"survival":0.5,"sites":100,"mu":0,"replicates":4},
                                 "events":[{"gen":0,"type":"sweep","s":0.2,"copies":800,"site":50}]})"));
    sweep.advance(20, 0);
    const Json then = sweep.sample();
    const double theory = then["track_theory"].number("track_theory");
    check(theory > 0.3 && theory < 0.45, "the expectation for an allele under selection is slower");
    near(mean(then["track"]), theory, 0.03, "and the allele follows it");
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
// ── Runs in the background ──────────────────────────────────────────────────
static Json ask(Api& api, const std::string& path, const std::string& body, int expect = 200) {
    const Response r = api.handle("/api/" + path, body);
    check(r.status == expect, path + " " + body.substr(0, 60) + ": status " + std::to_string(r.status) + " " + r.body.substr(0, 120));
    return Json::parse(r.body);
}
static std::string quoted(const Json& id) { return id.dump(); }
/// Wait until a run has stopped advancing; returns its last reply to /api/poll.
static Json finished(Api& api, const std::string& id, double after = 1e18) {
    for (int k = 0; k < 3000; ++k) {
        Json r = ask(api, "poll", "{\"id\":" + id + ",\"after\":" + Json(after).dump() + "}");
        if (!r["running"].boolean("running")) return r;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check(false, "the run did not end");
    return {};
}
/// The statistics of the samples, without the lines of allele frequencies.
static std::string figures(const Json::Array& samples) {
    std::string out;
    for (const Json& s : samples) {
        Json::Object o = s.object("sample");
        o.erase("alleles");
        out += Json(o).dump() + "\n";
    }
    return out;
}

// ── Ready-made models (models.hpp) ──────────────────────────────────────────
static double column(const Json& sample, const std::string& key) { return mean(sample["values"][key]); }

static void test_ready_models() {
    // What gensim says about them is complete: the page and `gensim models` rely on it.
    const Json all = describe_models();
    check(all.array("models").size() == 10 && models().size() == 10, "ten models");
    for (const Json& m : all.array("models")) {
        const std::string id = m["id"].string("id");
        std::vector<std::string> keys;
        for (const Json& c : m["columns"].array("columns")) keys.push_back(c["key"].string("key"));
        bool charted = !m["charts"].array("charts").empty();
        for (const Json& chart : m["charts"].array("charts"))
            for (const Json& k : chart["columns"].array("columns"))
                charted = charted && std::count(keys.begin(), keys.end(), k.string("column")) == 1;
        check(charted && m["params"].array("params").size() >= 6 && !m["question"].string("question").empty() &&
              !m["watch"].string("watch").empty() && m["stop"].number("stop") >= 10, id + " is described");

        // It runs, reports its columns for every replicate, and repeats.
        const std::string setup = "{\"settings\":{\"model\":\"" + id + "\",\"N\":120,\"replicates\":2,\"seed\":5}}";
        Engine a(Json::parse(setup)), b(Json::parse(setup));
        check(a.model() && a.model()->id == id && a.generation() == 0 && !a.extinct(), id + " starts");
        const Json first = a.sample();
        bool complete = first["g"].number("g") == 0 && first["n"].number("n") == 120 && first["alleles"].array("alleles").empty();
        for (const std::string& k : keys) complete = complete && first["values"][k].array(k.c_str()).size() == 2;
        check(complete, id + " reports its columns");
        const Json::Array often = a.advance(30, 1);
        (void)b.advance(30, 0);                          // sampling does not change the course
        check(often.size() == 30 && a.generation() == 30 && a.sample().dump() == b.sample().dump(), id + " repeats");
        check(a.state()["model"].string("model") == id && a.state()["settings"]["model"].string("model") == id &&
              a.initial()["N"].number("N") == 120 && a.state()["pending"].array("pending").empty(), id + " state");

        // Genotypes in the usual formats, but no family trees and no events.
        const auto vcf = a.export_genotypes("vcf", "x", 1, 10);
        check(vcf.size() == 1 && vcf[0].name == "x.vcf" && vcf[0].bytes.find("#CHROM") != std::string::npos &&
              a.export_genotypes("plink", "x", 0).size() == 2 && a.export_genotypes("eigenstrat", "x", 0).size() == 3,
              id + " exports genotypes");
        bool refused = false;
        try { (void)a.export_genotypes("trees", "x", 0); } catch (const std::invalid_argument&) { refused = true; }
        try { a.apply(event(R"({"type":"bottleneck","size":10,"duration":5})")); refused = false; } catch (const std::invalid_argument&) {}
        try { a.schedule(event(R"({"type":"bottleneck","size":10,"duration":5})"), 100); refused = false; } catch (const std::invalid_argument&) {}
        try { (void)a.export_genotypes("vcf", "x", 2); refused = false; } catch (const std::invalid_argument&) {}
        check(refused && a.ld_decay().array("ld").empty() && a.pca()["points"].array("points").empty(), id + " refuses what it cannot do");
    }
    check(rejects(R"({"settings":{"model":"nothing"}})") &&
          rejects(R"({"settings":{"model":"gene_drive","cost":2}})") &&
          rejects(R"({"settings":{"model":"gene_drive","mating":"sexual"}})") &&
          rejects(R"({"settings":{"model":"gene_drive","N":100.5}})") &&
          rejects(R"({"settings":{"model":"gene_drive","N":20000,"replicates":50}})") &&
          rejects(R"({"settings":{"model":"gene_drive"},"events":[{"gen":5,"type":"split","demes":2}]})"),
          "impossible settings of a model are refused");
    try { Engine e(Json::parse(R"({"settings":{"model":"niche","recovery":3}})")); check(false, "out of range"); }
    catch (const std::invalid_argument& e) { check(std::string(e.what()).rfind("recovery ", 0) == 0, "the message starts with the setting"); }

    // What they show.
    auto run = [](const std::string& settings, std::size_t generations) {
        Engine e(Json::parse("{\"settings\":" + settings + "}"));
        const Json start = e.sample();
        (void)e.advance(generations, 0);
        return std::pair{start, e.sample()};
    };
    {
        const auto [start, end] = run(R"({"model":"meiotic_drive"})", 150);
        near(column(end, "driver"), 0.75, 0.04, "a driver settles where drive and cost balance");
        near(end["expected"]["driver"].number("driver"), 0.75, 1e-6, "as expected");
        near(column(end, "mean_fitness"), end["expected"]["mean_fitness"].number("w"), 0.04, "and lowers mean fitness");
    }
    {
        Engine e(Json::parse(R"({"settings":{"model":"gene_drive"}})"));
        double peak = 0;
        for (const Json& s : e.advance(80, 1)) {
            peak = std::max(peak, column(s, "drive"));
            if (s["g"].number("g") == 12) near(column(s, "drive"), s["expected"]["drive"].number("drive"), 0.05, "a gene drive spreads as expected");
        }
        const Json end = e.sample();
        check(peak > 0.4 && column(end, "drive") < 0.02 && column(end, "resistant") > 0.95, "and is replaced by resistance");
    }
    {
        const auto [start, end] = run(R"({"model":"inversion","N":300,"replicates":4,"advantage":0.3})", 1500);
        near(column(end, "inverted"), 0.5, 0.08, "an inversion with an advantage in one copy is kept");
        check(column(end, "differences_inside") > 1.3 * column(end, "differences_outside") && column(end, "differences_outside") > 0,
              "the arrangements differ more within the inversion");
    }
    {
        const auto [s1, lost] = run(R"({"model":"epistasis","N":5000})", 150);
        const auto [s2, kept] = run(R"({"model":"epistasis","N":5000,"start":0.25})", 150);
        check(column(lost, "first") < 0.01 && lost["expected"]["first"].number("first") < 0.01, "two alleles that pay only together are lost while rare");
        check(column(kept, "first") > 0.5 && column(kept, "second") > 0.5, "and spread once common");
        near(column(kept, "together"), kept["expected"]["together"].number("together"), 0.05, "as expected");
        Engine linked(Json::parse(R"({"settings":{"model":"epistasis","N":5000,"start":0.25,"recombination":0.1,"cost":0.1}})"));
        (void)linked.advance(15, 0);
        const Json then = linked.sample();
        near(column(then, "together"), then["expected"]["together"].number("together"), 0.03, "also when they recombine rarely");
    }
    {
        const auto [start, end] = run(R"({"model":"culture"})", 60);
        check(column(start, "habit") == 1 && column(end, "allele") > 0.7 && column(end, "habit") > 0.9, "an allele that helps to learn spreads");
        const auto [s0, useless] = run(R"({"model":"culture","benefit":0})", 60);
        near(column(useless, "allele"), 0.2, 0.06, "but not for a habit without use");
    }
    {
        Engine e(Json::parse(R"({"settings":{"model":"marks"}})"));
        (void)e.advance(6, 0);
        const Json early = e.sample();
        (void)e.advance(394, 0);
        const Json late = e.sample();
        check(column(early, "trait_by_marks") > 1 && column(early, "trait_by_marks") > 5 * column(early, "trait_by_mutations"),
              "marks move the trait first");
        check(column(late, "trait_by_mutations") > column(late, "trait_by_marks"), "and mutations take their place");
        near(column(late, "trait"), 3, 0.25, "at the optimum");
        near(column(late, "trait"), column(late, "trait_by_marks") + column(late, "trait_by_mutations"), 1e-9, "the parts add up");
    }
    {
        Engine e(Json::parse(R"({"settings":{"model":"niche"}})"));
        double peak = 0, off = 0;
        for (const Json& s : e.advance(150, 1)) {
            peak = std::max(peak, column(s, "allele"));
            off = std::max(off, std::abs(column(s, "allele") - s["expected"]["allele"].number("allele")));
        }
        const Json end = e.sample();
        check(peak > 0.6 && off < 0.06, "an allele that uses its resource up overshoots, as expected");
        near(column(end, "allele"), 0.5, 0.04, "and settles");
        near(column(end, "resource"), 0.5, 0.04, "with the resource at the threshold");
    }
    {
        const auto [start, end] = run(R"({"model":"space","N":400,"length":30})", 800);
        check(column(end, "differences_near") > 0 && column(end, "differences_far") > 1.2 * column(end, "differences_near") &&
              column(end, "differences_mid") > column(end, "differences_near"), "neighbours are more alike than those far apart");
    }
    {
        const auto [start, end] = run(R"({"model":"networks","replicates":6})", 300);
        check(column(end, "robustness") > column(start, "robustness") + 0.08 && column(end, "settled") > 0.9,
              "networks become robust");
    }
    {
        Engine e(Json::parse(R"({"settings":{"model":"host_parasite","replicates":3}})"));
        double low = 1, high = 0, off = 0;
        for (const Json& s : e.advance(60, 1)) {
            const double h = s["values"]["host"].array("host")[0].number("host");
            low = std::min(low, h);
            high = std::max(high, h);
            off = std::max(off, std::abs(column(s, "host") - s["expected"]["host"].number("host")));
        }
        check(high - low > 0.25 && off < 0.12, "host and parasite go round, as expected");
        Engine fast(Json::parse(R"({"settings":{"model":"host_parasite","parasite_generations":3}})"));
        check(fast.sample()["expected"]["host"].is_null(), "no expectation with several parasite generations");
    }

    // Tables of `gensim run`.
    {
        Engine e(Json::parse(R"({"settings":{"model":"niche","N":100,"replicates":2}})"));
        const ResultColumns columns(e.model());
        std::ostringstream csv, tsv, json;
        write_header(csv, {"use"}, columns, TableFormat::Csv);
        write_rows(csv, e.sample(), columns, TableFormat::Csv, {"0.05"}, {"use"});
        check(csv.str() == "use,generation,replicate,individuals,allele,resource\n0.05,0,1,100,0.05,1\n0.05,0,2,100,0.05,1\n", "a model as CSV");
        write_header(tsv, {}, columns, TableFormat::Tsv);
        write_rows(tsv, e.sample(), columns, TableFormat::Tsv);
        check(tsv.str() == "generation\treplicate\tindividuals\tallele\tresource\n0\t1\t100\t0.05\t1\n0\t2\t100\t0.05\t1\n", "as TSV");
        write_header(json, {"mating"}, columns, TableFormat::JsonLines);
        write_rows(json, e.sample(), columns, TableFormat::JsonLines, {"sexual"}, {"mating"});
        const std::string line = json.str().substr(0, json.str().find('\n'));
        check(line == R"({"mating":"sexual","generation":0,"replicate":1,"individuals":100,"allele":0.05,"resource":1})" &&
              Json::parse(line)["resource"].number("resource") == 1, "as JSON lines");

        Engine standard(Json::parse(R"({"settings":{"N":20,"sites":50,"replicates":1}})"));
        std::ostringstream plain, lines;
        write_header(plain, {}, ResultColumns{}, TableFormat::Csv);
        write_rows(plain, standard.sample(), ResultColumns{}, TableFormat::Csv);
        check(plain.str() == "generation,replicate,individuals,pi,segregating_sites,mean_fitness,fis,fst,tracked_frequency,trait_mean,"
                             "trait_variance,tajimas_d,heritability,pi_autosomes,pi_x,pi_y,harmful_x,harmful_y,males\n"
                             "0,1,20,0,0,1,0,,,,,,,,,,,,\n", "the standard simulation as CSV, as before");
        write_rows(lines, standard.sample(), ResultColumns{}, TableFormat::JsonLines);
        check(Json::parse(lines.str())["males"].is_null() && Json::parse(lines.str())["pi"].number("pi") == 0, "and as JSON lines");
        bool refused = false;
        try { (void)table_format("xml"); } catch (const std::invalid_argument&) { refused = true; }
        check(refused && table_format("tsv") == TableFormat::Tsv, "formats by name");
        std::ostringstream list;
        list_models(list);
        check(list.str().find("host_parasite") != std::string::npos && list.str().find("cleavage = 0.9") != std::string::npos, "gensim models");
    }

    // Through the server's requests, and kept like any run.
    {
        const auto folder = std::filesystem::temp_directory_path() / ("gensim-test-models-" + std::to_string(std::random_device{}()));
        const std::string setup = R"({"settings":{"model":"gene_drive","N":200,"replicates":2,"cost":0.3},"title":"Drive"})";
        Engine direct(Json::parse(setup));
        Json::Array expected{direct.sample()};
        for (const Json& s : direct.advance(40, 1)) expected.push_back(s);
        std::string id;
        {
            Api api(folder);
            check(ask(api, "models", "{}")["models"].array("models").size() == 10, "the server lists the models");
            ask(api, "create", R"({"settings":{"model":"gene_drive","cost":7}})", 400);
            id = quoted(ask(api, "create", setup)["id"]);
            ask(api, "run", "{\"id\":" + id + ",\"until\":40}");
            const Json end = finished(api, id, -1);
            check(end["generation"].number("g") == 40 && figures(end["samples"].array("samples")) == figures(expected),
                  "a model runs in the background as it does alone");
            check(end["state"]["model"].string("model") == "gene_drive", "and says which it is");
            ask(api, "event", "{\"id\":" + id + R"(,"event":{"type":"split","demes":2},"gen":null})", 400);
            const Response vcf = api.handle("/api/export", "{\"id\":" + id + ",\"format\":\"vcf\",\"replicates\":[1],\"sample\":5}");
            check(vcf.status == 200 && vcf.body.find("ind4") != std::string::npos, "with genotypes to export");
            check(api.handle("/api/export", "{\"id\":" + id + ",\"format\":\"trees\",\"replicates\":[1]}").status == 400, "but no trees");
        }
        {
            Api api(folder);                             // after gensim has been started again
            const Json listed = ask(api, "runs", "{}");
            check(listed["runs"].array("runs").size() == 1 && listed["runs"].array("runs")[0]["settings"]["model"].string("model") == "gene_drive",
                  "a model's run is kept");
            const Json opened = ask(api, "open", "{\"id\":" + id + "}");
            check(opened["initial"]["cost"].number("cost") == 0.3 && figures(opened["samples"].array("samples")) == figures(expected),
                  "with its results");
            ask(api, "run", "{\"id\":" + id + ",\"until\":60}");
            const Json end = finished(api, id, 40);
            for (const Json& s : direct.advance(20, 1)) expected.push_back(s);
            check(end["generation"].number("g") == 60 && end["error"].string("error").empty() &&
                  end["samples"].array("samples").back().dump() == expected.back().dump(), "and continues where it was");
            ask(api, "delete", "{\"id\":" + id + "}");
        }
        std::filesystem::remove_all(folder);
    }
}


static void test_runs() {
    const std::string setup = R"({"settings":{"N":60,"sites":200,"init_sites":40,"mu":2e-5,"replicates":3,"seed":11},
        "events":[{"gen":40,"type":"sweep","s":0.3,"h":0.5,"copies":5,"reintroduce":true},{"gen":90,"type":"bottleneck","size":20,"duration":10}],
        "title":"First"})";

    // What one gets without the server
    Engine direct(Json::parse(setup));
    Json::Array expected{direct.sample()};
    for (const Json& s : direct.advance(150, 1)) expected.push_back(s);

    {   // In the background, in one go
        Api api;
        const std::string id = quoted(ask(api, "create", setup)["id"]);
        check(ask(api, "runs", "{}")["runs"].array("runs").empty(), "a run that has not advanced is not listed");
        check(ask(api, "run", "{\"id\":" + id + ",\"until\":150}")["running"].boolean("running"), "running");
        const Json end = finished(api, id, -1);
        check(end["generation"].number("g") == 150 && end["error"].string("error").empty(), "reaches the generation asked for");
        check(figures(end["samples"].array("samples")) == figures(expected), "same results as without the server");
        check(!end["analysis"]["pca"].is_null() && !end["analysis"]["ld"].is_null(), "with the analysis of the end");
        const Json later = ask(api, "poll", "{\"id\":" + id + ",\"after\":140,\"analysis\":" + end["analysis_version"].dump() + "}");
        check(later["samples"].array("samples").size() == 10 && later["analysis"].is_null(), "poll gives what is new only");
        const Json all = ask(api, "runs", "{}");
            const auto& listed = all["runs"].array("runs");
        check(listed.size() == 1 && listed[0]["title"].string("title") == "First" && listed[0]["generation"].number("g") == 150 &&
              listed[0]["settings"]["N"].number("N") == 60, "listed");

        // Every point of a line says which site it is, so that a part of the samples is enough.
        bool complete = true;
        std::size_t points = 0;
        for (const Json& s : end["samples"].array("samples"))
            for (const Json& a : s["alleles"].array("alleles")) {
                ++points;
                complete = complete && a["site"].is_number() && a["s"].is_number();
            }
        check(points > 100 && complete, "lines of allele frequencies are complete");
    }

    {   // In pieces: paused, slowed down, stepped, with the target moved
        Api api;
        const std::string id = quoted(ask(api, "create", setup)["id"]);
        ask(api, "run", "{\"id\":" + id + ",\"until\":150,\"speed\":200}");
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        const Json paused = ask(api, "pause", "{\"id\":" + id + "}");
        const double at = paused["generation"].number("g");
        check(!paused["running"].boolean("running") && at >= 10 && at <= 80, "at the speed asked for: " + std::to_string(at));
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        check(ask(api, "poll", "{\"id\":" + id + "}")["generation"].number("g") == at, "paused");
        ask(api, "advance", "{\"id\":" + id + ",\"generations\":3,\"every\":1,\"budget_ms\":1000}");
        ask(api, "run", "{\"id\":" + id + ",\"until\":100}");
        ask(api, "run", "{\"id\":" + id + ",\"until\":150}");           // while it is advancing, or just after
        const Json end = finished(api, id, -1);
        check(end["generation"].number("g") == 150, "reaches the new target");
        check(figures(end["samples"].array("samples")) == figures(expected), "same results in pieces");
        ask(api, "run", "{\"id\":" + id + ",\"until\":-1}", 400);
        ask(api, "run", "{\"id\":" + id + ",\"until\":200,\"speed\":-1}", 400);
        ask(api, "poll", R"({"id":"nobody"})", 410);
    }

    {   // Released at the target: for the runs of a comparison
        Api api;
        std::vector<std::string> ids;
        bool same = true, released = true;
        for (std::size_t pair = 0; pair < Api::kMaxLive; ++pair) {           // two at a time, more than fit in all
            for (int k = 0; k < 2; ++k) {
                ids.push_back(quoted(ask(api, "create", setup)["id"]));
                ask(api, "run", "{\"id\":" + ids.back() + ",\"until\":150,\"release\":true}");
            }
            for (std::size_t k = ids.size() - 2; k < ids.size(); ++k) {
                const Json end = finished(api, ids[k], -1);
                same = same && figures(end["samples"].array("samples")) == figures(expected);
                released = released && !end["live"].boolean("live") && !end["analysis"]["pca"].is_null();
            }
        }
        check(same && released, "released runs leave their results and make room for more");
        ask(api, "run", "{\"id\":" + ids[0] + ",\"until\":160}");
        const Json on = finished(api, ids[0]);
        check(on["generation"].number("g") == 160 && on["live"].boolean("live"), "and can go on");
    }

    {   // An event while it is advancing
        Api api;
        const std::string id = quoted(ask(api, "create", setup)["id"]);
        ask(api, "run", "{\"id\":" + id + ",\"until\":100000,\"speed\":500}");
        const Json changed = ask(api, "event", "{\"id\":" + id + R"(,"event":{"type":"set","values":{"mu":1e-4}}})");
        check(changed["state"]["settings"]["mu"].number("mu") == 1e-4, "event while advancing");
        check(ask(api, "poll", "{\"id\":" + id + "}")["running"].boolean("running"), "and it goes on");
        const double at = ask(api, "pause", "{\"id\":" + id + "}")["generation"].number("g");
        // The same events without the server
        const Json state = ask(api, "state", "{\"id\":" + id + "}")["state"];
        Json::Array events = state["log"].array("log");
        for (const Json& e : state["pending"].array("pending")) events.push_back(e);
        Json::Object again = Json::parse(setup).object("setup");
        again["events"] = events;
        Engine same{Json(again)};
        (void)same.advance(std::size_t(at), 0);
        const Json last = ask(api, "poll", "{\"id\":" + id + "}");
        check(last["samples"].array("samples").back()["g"].number("g") == at &&
              same.sample()["pi"].dump() == last["samples"].array("samples").back()["pi"].dump(), "repeatable from its events");
    }

    {   // Not more samples than kMaxSamples
        Api api;
        const std::string id = quoted(ask(api, "create", R"({"settings":{"N":30,"sites":100,"init_sites":30,"mu":1e-4,"replicates":1,"seed":3},
            "events":[{"gen":10,"type":"sweep","s":0.5,"h":0.5,"copies":3,"reintroduce":true}]})")["id"]);
        ask(api, "run", "{\"id\":" + id + ",\"until\":3000,\"speed\":100000}");    // not "as fast as possible": starts with every sample
        const Json end = finished(api, id, -1);
        const auto& samples = end["samples"].array("samples");
        const double every = end["every"].number("every");
        bool regular = true, ordered = true;
        std::map<double, std::vector<std::pair<double, double>>> lines;      // k → (generation, frequency)
        for (std::size_t k = 0; k < samples.size(); ++k) {
            const double g = samples[k]["g"].number("g");
            regular = regular && std::fmod(g, every) == 0;
            ordered = ordered && (k == 0 || g > samples[k - 1]["g"].number("g"));
            for (const Json& a : samples[k]["alleles"].array("alleles"))
                lines[a["k"].number("k")].emplace_back(a["g"].is_null() ? g : a["g"].number("g"), a["f"].number("f"));
        }
        check(samples.size() <= Api::kMaxSamples && samples.size() > Api::kMaxSamples / 2 && every == 8,
              "samples are thinned: " + std::to_string(samples.size()) + " every " + std::to_string(int(every)));
        check(regular && ordered, "to regular generations, in order");
        // Where lines start and end survives the thinning: some start or end between the samples kept.
        std::size_t between = 0, ended = 0;
        bool forward = true;
        for (const auto& [k, points] : lines) {
            between += std::fmod(points.front().first, every) != 0 || std::fmod(points.back().first, every) != 0;
            ended   += points.back().second == 0 || points.back().second == 1;
            for (std::size_t i = 1; i < points.size(); ++i) forward = forward && points[i].first >= points[i - 1].first;
        }
        check(lines.size() > 20 && between > 5 && ended + 45 > lines.size() && forward,
              "starts and ends of lines are kept: " + std::to_string(between) + " of " + std::to_string(lines.size()));
    }

    {   // Only kMaxLive simulations in memory: the results of the others stay, and they can go on
        Api api;
        std::vector<std::string> ids;
        for (std::size_t k = 0; k < Api::kMaxLive + 1; ++k) {
            ids.push_back(quoted(ask(api, "create", setup)["id"]));
            ask(api, "run", "{\"id\":" + ids.back() + ",\"until\":60}");
            finished(api, ids.back());
        }
        const Json first = ask(api, "open", "{\"id\":" + ids[0] + "}");
        check(!first["live"].boolean("live") && first["samples"].array("samples").size() == 61, "results stay without the simulation");
        ask(api, "advance", "{\"id\":" + ids[0] + ",\"generations\":1,\"every\":1,\"budget_ms\":100}", 409);
        ask(api, "state", "{\"id\":" + ids[0] + "}");
        ask(api, "run", "{\"id\":" + ids[0] + ",\"until\":150}");
        const Json end = finished(api, ids[0], -1);
        check(end["live"].boolean("live") && end["generation"].number("g") == 150, "goes on after being repeated");
        check(figures(end["samples"].array("samples")) == figures(expected), "with the same results");
        check(!ask(api, "open", "{\"id\":" + ids[1] + "}")["live"].boolean("live"), "another one made way");

        // All of them advancing: no further one
        for (std::size_t k = 1; k < ids.size(); ++k) ask(api, "run", "{\"id\":" + ids[k] + ",\"until\":1000000,\"speed\":1}");
        check(ask(api, "create", setup, 400)["error"].string("error").find("Pause one") != std::string::npos, "too many at once");
        ask(api, "pause", "{\"id\":" + ids[1] + "}");
        const std::string fresh = quoted(ask(api, "create", setup)["id"]);
        ask(api, "create", "{\"replaces\":" + fresh + "}");
        ask(api, "poll", "{\"id\":" + fresh + "}", 410);              // had not advanced
    }

    {   // On disk
        const auto folder = std::filesystem::temp_directory_path() / ("gensim-test-runs-" + std::to_string(std::random_device{}()));
        std::string id, other;
        Json before;
        {
            Api api(folder);
            id = quoted(ask(api, "create", setup)["id"]);
            ask(api, "run", "{\"id\":" + id + ",\"until\":70}");
            finished(api, id);
            before = ask(api, "open", "{\"id\":" + id + "}");
            other = quoted(ask(api, "create", setup)["id"]);
            ask(api, "run", "{\"id\":" + other + ",\"until\":1000000,\"speed\":100}");     // still advancing when gensim ends
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            (void)ask(api, "create", setup);                                                  // never advanced: not kept
        }
        std::size_t files = 0;
        for (const auto& entry : std::filesystem::directory_iterator(folder)) files += entry.path().extension() == ".json";
        check(files == 2, "a file for each run that advanced: " + std::to_string(files));
        std::ofstream(folder / "other.json") << "not a run\n";
        {
            Api api(folder);
            const Json all = ask(api, "runs", "{}");
            const auto& listed = all["runs"].array("runs");
            check(listed.size() == 2 && !listed[0]["running"].boolean("running"), "found again, at rest");
            const Json after = ask(api, "open", "{\"id\":" + id + "}");
            check(after["samples"].dump() == before["samples"].dump() && after["state"].dump() == before["state"].dump() &&
                  after["analysis"].dump() == before["analysis"].dump() && after["initial"].dump() == before["initial"].dump() &&
                  after["title"].string("title") == "First" && !after["live"].boolean("live"), "with the same results");
            ask(api, "export", "{\"id\":" + id + ",\"format\":\"vcf\"}", 409);
            ask(api, "run", "{\"id\":" + id + ",\"until\":150}");
            const Json end = finished(api, id, -1);
            check(end["generation"].number("g") == 150, "continued after a restart");
            check(figures(end["samples"].array("samples")) == figures(expected), "with the same results as in one go");
            const double reached = ask(api, "open", "{\"id\":" + other + "}")["generation"].number("g");
            check(reached >= 5 && reached < 1000, "the one that was advancing was saved as it was");
            ask(api, "delete", "{\"id\":" + other + "}");
        }
        {
            Api api(folder);
            const Json all = ask(api, "runs", "{}");
            const auto& listed = all["runs"].array("runs");
            check(listed.size() == 1 && listed[0]["generation"].number("g") == 150, "deleted for good, and the other saved again");
            std::ofstream(folder / (id.substr(1, id.size() - 2) + ".json")) << listed[0].dump() << "\nbroken\n";
        }
        {
            Api api(folder);
            check(ask(api, "open", "{\"id\":" + id + "}", 400)["error"].string("error").find("cannot be read") != std::string::npos,
                  "a damaged file is reported");
        }
        std::filesystem::remove_all(folder);
        Api nowhere(folder / "a" / "b");                                   // made when needed
        const std::string made = quoted(ask(nowhere, "create", setup)["id"]);
        ask(nowhere, "run", "{\"id\":" + made + ",\"until\":5}");
        finished(nowhere, made);
        ask(nowhere, "pause", "{\"id\":" + made + "}");
        check(std::filesystem::exists(folder / "a" / "b" / (made.substr(1, made.size() - 2) + ".json")), "the folder is made");
        std::filesystem::remove_all(folder);
    }
}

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
    const auto analysis = body(post("/api/analysis", R"({"id":)" + id + "}"));
    check(!analysis["ld"].is_null() && !analysis["along"].is_null() && !analysis["pca"]["points"].is_null(), "analysis");
    const auto tree = body(post("/api/tree", R"({"id":)" + id + R"(,"site":7,"individuals":5})"));
    check(tree["tree"]["nodes"].array("nodes").size() >= 10 && tree["tree"]["site"].number("site") == 7, "family tree");
    check(status(post("/api/tree", R"({"id":)" + id + R"(,"site":8,"individuals":5})")) == 200 &&
          status(post("/api/tree", R"({"id":)" + id + R"(,"site":50,"individuals":5})")) == 400 &&
          status(post("/api/tree", R"({"id":)" + id + R"(,"site":7,"individuals":500})")) == 400, "family tree: other sites, and what is refused");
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
    // A run that has advanced is kept when the page moves on to another.
    check(status(post("/api/create", R"({"replaces":)" + id + "}")) == 200, "replacement");
    check(status(post("/api/advance", advance)) == 200, "the replaced run is kept");
    const Json kept = body(post("/api/runs", "{}"));
    check(kept["runs"].array("runs").size() == 1 && kept["runs"].array("runs")[0]["id"].dump() == id, "and listed");
    check(status(post("/api/delete", "{\"id\":" + id + "}")) == 200, "delete");
    check(status(post("/api/advance", advance)) == 410, "deleted");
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
    test_models();
    test_ready_models();
    test_analysis();
    test_young_pair();
    test_runs();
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
