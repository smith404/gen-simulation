// =============================================================================
// coevolution.hpp — Host and parasite: two populations that select each other.
//
//   Interaction    who infects whom (matching alleles or gene for gene), and
//                  what infection costs the host and gives the parasite
//   Coevolution    a driver that advances two AdvancedSimulations together,
//                  one generation each, with the fitness of each depending on
//                  the genotypes present in the other
//   matching_allele_after()
//                  the expected course for one site with two alleles
//
// In each generation both populations are counted first, then each takes its
// step with the other as it was counted, so neither goes first.  Parasites
// can have several generations for each of the hosts (parasite_generations),
// all on the hosts as they were counted.
//
// A host individual has two haplotypes, and so has a parasite.  The chance
// that a parasite infects a host is the share of the four pairs of one
// haplotype of each in which the parasite's haplotype infects the host's:
//
//   matching alleles   the two carry the same allele at every site of the
//                      interaction.  The parasite does best on the commonest
//                      host, so rare hosts are favoured, and the frequencies
//                      in both go round in cycles.
//   gene for gene      at every site, a host haplotype is resistant if it has
//                      an allele other than the reference, and a parasite
//                      haplotype is virulent likewise.  Infection fails if at
//                      any site the host is resistant and the parasite not
//                      virulent.  Give resistance and virulence a cost (the
//                      selection coefficient of the alleles, with a fitness
//                      policy that uses it), or both simply spread.
//
// The fitness of a host is multiplied by 1 − virulence × (share of the
// parasites that infect it), and that of a parasite by
// 1 − benefit × (share of the hosts it fails to infect).
//
// Alleles are compared by their numbers, so the two populations must number
// them alike: use alleles from new_allele() made in the same order in both
// tables, or one table for both, or BernoulliFiniteAlleles.
// =============================================================================
#pragma once

#include "types.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gensim {

struct Interaction {
    enum class Kind { MatchingAllele, GeneForGene };
    Kind kind = Kind::MatchingAllele;

    std::vector<SiteIndex> host_sites{};        // the sites of the interaction in the hosts
    std::vector<SiteIndex> parasite_sites{};    // and in the parasites, in the same order

    double virulence = 0.5;    // what infection costs a host
    double benefit   = 0.5;    // what a parasite loses on a host it cannot infect

    using Type = std::vector<AlleleID>;         // the alleles of one haplotype at the sites

    /// Does a parasite haplotype infect a host haplotype?
    [[nodiscard]] bool infects(const Type& host, const Type& parasite) const noexcept {
        if (kind == Kind::MatchingAllele) return host == parasite;
        for (std::size_t k = 0; k < host.size(); ++k)
            if (host[k] != kRefAllele && parasite[k] == kRefAllele) return false;
        return true;
    }
};

namespace detail {

using TypeCounts = std::map<Interaction::Type, double>;

template <typename Storage>
[[nodiscard]] Interaction::Type type_of(const Storage& storage, std::size_t hap, const std::vector<SiteIndex>& sites) {
    Interaction::Type type(sites.size());
    for (std::size_t k = 0; k < sites.size(); ++k) type[k] = storage.get(hap, sites[k]);
    return type;
}

/// Share of the haplotypes of each type.
template <typename Storage>
[[nodiscard]] TypeCounts count_types(const Storage& storage, const std::vector<SiteIndex>& sites) {
    TypeCounts counts;
    const std::size_t H = storage.num_haplotypes();
    for (std::size_t h = 0; h < H; ++h) counts[type_of(storage, h, sites)] += 1.0 / double(H);
    return counts;
}

}  // namespace detail

// ─────────────────────────────────────────────────────────────────────────────
// Coevolution — the driver
// ─────────────────────────────────────────────────────────────────────────────
template <typename HostSim, typename ParasiteSim>
class Coevolution {
public:
    /// Couples the two simulations, which must outlive this object.  Their
    /// hooks are kept.  Advance them with step() or run() from here on: run
    /// on their own, they are not coupled.
    Coevolution(HostSim& hosts, ParasiteSim& parasites, Interaction how)
        : hosts_{hosts}, parasites_{parasites}, state_{std::make_shared<State>()}
    {
        if (how.host_sites.empty() || how.host_sites.size() != how.parasite_sites.size())
            throw std::invalid_argument("An interaction needs as many sites in the hosts as in the parasites, and at least one");
        for (const SiteIndex s : how.host_sites)
            if (s >= hosts.population().storage().num_sites()) throw std::out_of_range("A site of the interaction is outside the host genome");
        for (const SiteIndex s : how.parasite_sites)
            if (s >= parasites.population().storage().num_sites()) throw std::out_of_range("A site of the interaction is outside the parasite genome");
        if (!(how.virulence >= 0.0 && how.virulence <= 1.0) || !(how.benefit >= 0.0 && how.benefit <= 1.0))
            throw std::invalid_argument("Virulence and benefit must be in [0, 1]");
        state_->how = std::move(how);

        auto host_before = std::move(hosts.events().on_pre_selection_mut);
        hosts.events().on_pre_selection_mut = [before = std::move(host_before), state = state_](Generation g, auto& pop) {
            if (before) before(g, pop);
            if (!state->active) return;
            // The share of the parasites that infect each type of host haplotype
            adjust(pop, state->how.host_sites, [&](const Interaction::Type& host) {
                double infected = 0.0;
                for (const auto& [parasite, share] : state->parasites)
                    if (state->how.infects(host, parasite)) infected += share;
                return infected;
            }, [&](double infected) { return 1.0 - state->how.virulence * infected; });
        };
        auto parasite_before = std::move(parasites.events().on_pre_selection_mut);
        parasites.events().on_pre_selection_mut = [before = std::move(parasite_before), state = state_](Generation g, auto& pop) {
            if (before) before(g, pop);
            if (!state->active) return;
            adjust(pop, state->how.parasite_sites, [&](const Interaction::Type& parasite) {
                double infected = 0.0;
                for (const auto& [host, share] : state->hosts)
                    if (state->how.infects(host, parasite)) infected += share;
                return infected;
            }, [&](double infected) { return 1.0 - state->how.benefit * (1.0 - infected); });
        };
    }

    /// Generations of the parasites for each generation of the hosts.  With
    /// several, the parasites keep up with the hosts, whichever host is common
    /// is the most infected, and rare hosts have a lasting advantage.
    Generation parasite_generations = 1;

    /// One generation of the hosts, and `parasite_generations` of the
    /// parasites.  Does nothing once either has died out.
    void step() {
        if (hosts_.extinct() || parasites_.extinct()) return;
        count();
        state_->active = true;
        try {
            hosts_.run(1);
            parasites_.run(std::max<Generation>(1, parasite_generations));
        } catch (...) {
            state_->active = false;
            throw;
        }
        state_->active = false;
    }

    /// `generations` of each, calling `each(generation, host population,
    /// parasite population)` after every one.
    template <typename Each>
    void run(Generation generations, Each&& each) {
        for (Generation g = 0; g < generations && !hosts_.extinct() && !parasites_.extinct(); ++g) {
            step();
            each(hosts_.generation(), hosts_.population(), parasites_.population());
        }
    }
    void run(Generation generations) {
        run(generations, [](Generation, const auto&, const auto&) {});
    }

    /// Chance that a random parasite infects a random host, as they are now.
    [[nodiscard]] double infection_rate() {
        count();
        double rate = 0.0;
        for (const auto& [host, h] : state_->hosts)
            for (const auto& [parasite, p] : state_->parasites)
                if (state_->how.infects(host, parasite)) rate += h * p;
        return rate;
    }

    [[nodiscard]] const Interaction& interaction() const noexcept { return state_->how; }

private:
    struct State {
        Interaction how;
        detail::TypeCounts hosts, parasites;
        bool active = false;
    };

    void count() {
        state_->hosts = detail::count_types(hosts_.population().storage(), state_->how.host_sites);
        state_->parasites = detail::count_types(parasites_.population().storage(), state_->how.parasite_sites);
    }

    // Multiply the fitness of every individual by factor(mean of exposure() over its two haplotypes).
    template <typename Pop, typename Exposure, typename Factor>
    static void adjust(Pop& pop, const std::vector<SiteIndex>& sites, Exposure&& exposure, Factor&& factor) {
        std::map<Interaction::Type, double> known;
        std::vector<Fitness> w = pop.fitness();
        for (std::size_t i = 0; i < w.size(); ++i) {
            double sum = 0.0;
            for (std::size_t k = 0; k < 2; ++k) {
                Interaction::Type type = detail::type_of(pop.storage(), 2 * i + k, sites);
                auto it = known.find(type);
                if (it == known.end()) it = known.emplace(std::move(type), exposure(type)).first;
                sum += it->second;
            }
            w[i] *= std::max(0.0, factor(0.5 * sum));
        }
        pop.set_fitness(std::move(w));
    }

    HostSim& hosts_;
    ParasiteSim& parasites_;
    std::shared_ptr<State> state_;
};

// ─────────────────────────────────────────────────────────────────────────────
// Expectation: matching alleles at one site with two alleles
// ─────────────────────────────────────────────────────────────────────────────
struct CoevolutionState {
    double host     = 0.5;     // frequency of the first allele among the hosts
    double parasite = 0.5;     // and of the same allele among the parasites
};

/// The frequencies a generation later in two large populations that mate at
/// random, for Interaction::Kind::MatchingAllele with one site and two alleles.
[[nodiscard]] inline CoevolutionState matching_allele_after(CoevolutionState now, double virulence, double benefit) {
    const auto next = [](double p, double other, auto&& fitness) {
        // Chance of infection for the three genotypes: both copies match with
        // chance `other`, one of them always matches half the time.
        const double w2 = fitness(other), w1 = fitness(0.5), w0 = fitness(1.0 - other), q = 1.0 - p;
        const double mean = p * p * w2 + 2.0 * p * q * w1 + q * q * w0;
        return mean > 0.0 ? (p * p * w2 + p * q * w1) / mean : p;
    };
    CoevolutionState out;
    out.host     = next(now.host, now.parasite, [&](double infected) { return 1.0 - virulence * infected; });
    out.parasite = next(now.parasite, now.host, [&](double infected) { return 1.0 - benefit * (1.0 - infected); });
    return out;
}

}  // namespace gensim
