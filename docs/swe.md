# Software Engineering Practices and Principles

## Key software development practices:

- **Cohesion**: We strive to achieve high cohesion in our software components, ensuring that each module has a clear, well-defined purpose and minimal dependencies on other modules. Configuration, data classes, components, and services should each have an explicit responsibility and expose only the interactions needed by their consumers.

- **Decoupling**: We decouple our software components to reduce interdependencies and improve modularity. Components interact through strongly typed data and explicit contracts, such as interfaces, schemas, and service boundaries, rather than relying on implementation details. Through inversion of control, core platform code calls registered contracts without encoding domain-specific rules. This makes substitutions, testing, and future orchestration safer.

- **Composition**: We compose our software from smaller, reusable building blocks and maintained libraries with clear connection contracts. A single source of truth (SSOT) and don't-repeat-yourself (DRY) design reduce duplicated models, rules, and configuration while enabling complex workflows to be assembled from simple parts before introducing distributed services.

- **Contracts and implementation**: Define the data shapes, interfaces, invariants, and dependencies needed for a feature before implementing it. Design contracts that can support the expected complexity, but implement only the behavior currently required. Keep it simple (KISS), avoid speculative features (YAGNI), and verify assumptions with runnable tests and evidence before claiming guarantees.

## Developer experience and code layout

Developer experience is a design concern: contributors should be able to find
the owning component, run a focused check, and understand the required
evidence without learning the entire system first. Code layout should make
ownership, dependency direction, public interfaces, tests, and operational
configuration easy to discover.

Keep business or domain logic readable and independent from deployment
mechanics. Host paths, credentials, retries, timeouts, backend selection, and
target-specific diagnostics belong behind explicit infrastructure interfaces,
not in the core behavior being tested. Use the narrowest relevant check first,
then broaden validation as a change crosses component boundaries. Do not claim
behavior is qualified when its integration effect, negative path, or deployment
evidence has not been exercised; record the missing evidence explicitly.


Important technical articles:

- [Understanding Interfaces, Composition, and Inheritance](https://medium.com/@siva.veeravarapu/understanding-interfaces-composition-and-inheritance-in-c-with-bird-example-7a9c8897f068)

- [Coupling and cohesion in OOP](https://ducmanhphan.github.io/2019-03-23-Coupling-and-Cohension-in-OOP/)


## Important non-functional requirements:

Our architecture is guided by the following quality attributes, scaled proportionally to the active deployment profile. These are design and verification requirements, not claims that all controls are implemented or independently validated.

- **Modularity**: We break down the system into cohesive modules and packages that can be developed, tested, and reasoned about separately, with enforced import boundaries. A module boundary is a logical and contract boundary; it does not require separate deployment by default.

- **Scalability**: Separate stateful storage, request handling, and bounded background execution so the system can evolve from a local single-instance setup to shared multi-user deployments as data volumes, user loads, and complexity increase. Introduce scaling infrastructure only when measured workloads and operational requirements justify it; these boundaries alone do not establish multi-instance safety.

- **Flexibility**: We prioritize flexibility in our architecture to accommodate changing requirements and evolving domain needs. Stable contracts, typed schemas, declarative configuration, and composition allow components, views, and workflows to be adapted without encoding domain changes in the platform kernel. We use design patterns, services, and APIs where they reduce coupling, not as ceremony.

- **Security**: Require authentication, least-privilege access control, explicit capability boundaries, input/schema validation, fail-closed defaults, and encryption appropriate to the data and deployment. Validation alone does not isolate untrusted executable code. Verify security controls and data handling against the deployment's threat model and applicable privacy policies rather than claiming compliance from architectural intent.

- **Performance**: Optimize through bounded workloads, efficient algorithms and data structures, and measured resource budgets. Measure actual latency, throughput, and resource growth to identify bottlenecks before adding caching layers or infrastructure complexity.

- **Reliability**: Design for predictable recovery and state integrity using defined atomic persistence boundaries, idempotent operations, explicit timeout/cancellation handling, and crash reconciliation. Do not assume atomicity across separate stores or exactly-once execution. Test failure and backup/restore scenarios; add redundancy and failover where availability requirements justify them, not as an unverified default guarantee.

- **Maintainability**: Follow coding standards, prefer established libraries over custom engines, document contracts and decisions, and conduct code reviews. Use version control, automated conformance testing, and continuous integration to protect agreed interfaces, detect regressions early, and facilitate collaboration among team members.


## Architectural decisions:

Record significant architectural decisions, evaluated options, trade-offs,
evidence, and consequences using the team's agreed Architectural Decision
Record format and location. Keep proposed decisions distinct from accepted
ones; supersede a materially changed accepted decision rather than silently
rewriting its history.

![Architectural Decisions](https://miro.medium.com/v2/resize:fit:700/1*iv0COuKXxEQBIY67h3KMag.png)


Important technical articles:

- [Step-Wise Guide to Architectural Decisions](https://medium.com/oolooroo/a-step-wise-guide-to-architectural-decisions-ee7304871a71)


Documentation of Architectural Decision Records should follow the team's
approved internal conventions.

